import copy
import torch
import numpy as np
from config import cfg
from collections import OrderedDict
import time


class Federation:
    def __init__(self, global_parameters, rate, label_split):
        self.global_parameters = global_parameters
        self.rate = rate
        self.label_split = label_split
        self.make_model_rate()
        
        # Store global Fisher importance (normalized for selection)
        self.global_fisher = OrderedDict()
        # Store raw Fisher for proper aggregation
        self.global_fisher_raw = OrderedDict()
        
        for k, v in global_parameters.items():
            self.global_fisher[k] = torch.zeros_like(v, dtype=torch.float32)
            self.global_fisher_raw[k] = torch.zeros_like(v, dtype=torch.float32)
        
        # EMA configuration
        self.fisher_ema_alpha = cfg.get('fisher_ema_alpha', 0.9)
        
        # Warmup period
        self.fisher_warmup_rounds = cfg.get('fisher_warmup_rounds', 5)
        self.current_round = 0
        
        # Metrics tracking
        self.fisher_metrics = {
            'use_fisher': cfg.get('use_fisher_splitting', True),
            'fisher_update_time': [],
            'round': 0,
            'fisher_activated': False
        }
        
        self.client_data_sizes = {}



    def make_model_rate(self):
        if cfg['model_split_mode'] == 'dynamic':
            rate_idx = torch.multinomial(torch.tensor(cfg['proportion']), num_samples=cfg['num_users'],
                                         replacement=True).tolist()
            self.model_rate = np.array(self.rate)[rate_idx]
        elif cfg['model_split_mode'] == 'fix':
            self.model_rate = np.array(self.rate)
        else:
            raise ValueError('Not valid model split mode')
        return

    def update_client_data_sizes(self, user_idx, data_sizes):
        """Track client data sizes for weighted aggregation"""
        for i, uid in enumerate(user_idx):
            self.client_data_sizes[uid] = data_sizes[i]

    def update_fisher_scores(self, user_idx, fisher_scores, param_idx, data_sizes):
        """Update global Fisher with proper normalization handling"""
        start_time = time.time()
        
        if len(fisher_scores) == 0:
            print("Warning: No Fisher scores to update")
            return
        
        count = OrderedDict()
        total_data_size = sum(data_sizes)
        
        if total_data_size == 0:
            print("Warning: Total data size is 0")
            return
        
        for k, v in self.global_parameters.items():
            parameter_type = k.split('.')[-1]
            count[k] = torch.zeros_like(v, dtype=torch.float32, device=v.device)
            tmp_fisher_raw = torch.zeros_like(v, dtype=torch.float32, device=v.device)
            
            for m in range(len(fisher_scores)):
                if k not in fisher_scores[m]:
                    continue
                
                # Weight by client data size
                client_weight = data_sizes[m] / total_data_size
                
                # Fisher is already normalized to [0,1] per client
                fisher_m = fisher_scores[m][k]
                
                if 'weight' in parameter_type or 'bias' in parameter_type:
                    if parameter_type == 'weight' and v.dim() > 1:
                        indices = torch.meshgrid(param_idx[m][k])
                        tmp_fisher_raw[indices] += (fisher_m * client_weight).to(v.device)
                        count[k][indices] += client_weight
                    else:
                        tmp_fisher_raw[param_idx[m][k]] += (fisher_m * client_weight).to(v.device)
                        count[k][param_idx[m][k]] += client_weight
                else:
                    tmp_fisher_raw += (fisher_m * client_weight).to(v.device)
                    count[k] += client_weight
            
            # Normalize by coverage
            mask = count[k] > 0
            if mask.any():
                tmp_fisher_raw[mask] = tmp_fisher_raw[mask] / count[k][mask]
                
                # Store raw aggregated Fisher with EMA
                self.global_fisher_raw[k] = (self.fisher_ema_alpha * self.global_fisher_raw[k] + 
                                            (1 - self.fisher_ema_alpha) * tmp_fisher_raw)
                
                # Per-layer normalization for selection
                fisher_min = self.global_fisher_raw[k].min()
                fisher_max = self.global_fisher_raw[k].max()
                
                if fisher_max - fisher_min > 1e-10:
                    self.global_fisher[k] = (self.global_fisher_raw[k] - fisher_min) / (fisher_max - fisher_min)
                else:
                    self.global_fisher[k] = torch.ones_like(v, dtype=torch.float32)
        
        elapsed_time = time.time() - start_time
        self.fisher_metrics['fisher_update_time'].append(elapsed_time)
        return

    def _rolling_output_idx(self, layer_key, output_size, local_output_size, client_rank, device):
        """
        FedRolex rolling window — paper Equation (4), Section 3.2:

          j_hat = j mod K_i
          S_n,i(j) = {j_hat, j_hat+1, ..., j_hat + k - 1} mod K_i

        where:
          j      = current round number (self.current_round)
          K_i    = output_size (global model width for this layer)
          k      = local_output_size = floor(beta_n * K_i)

        All clients in the same round share the same starting index j_hat.
        Per-client diversity comes solely from different capacities (different k).
        Window advances by 1 channel per round, cycling every K_i rounds.
        """
        j_hat = self.current_round % output_size
        model_idx = torch.arange(output_size, device=device)
        model_idx = torch.roll(model_idx, -j_hat, -1)  # rotate so j_hat is first
        out_idx = model_idx[:local_output_size]
        if cfg.get('print_masks', 'none') == 'full':
            print(f"[SPLIT] layer={layer_key} rank={client_rank} round={self.current_round} "
                  f"out={output_size} k={local_output_size} j_hat={j_hat} out_idx[:4]={out_idx[:4].tolist()}")
        return out_idx

    def split_model_fisher_aware(self, user_idx):
        """
        Fisher-aware neuron selection.
        During warmup (Fisher not yet populated) falls back to FedRolex rolling.
        Once Fisher is ready, uses top-k by importance score.
        """
        start_time = time.time()
        
        if cfg['model_name'] == 'conv':
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            output_weight_name = [k for k in self.global_parameters.keys() if 'weight' in k][-1]
            output_bias_name = [k for k in self.global_parameters.keys() if 'bias' in k][-1]
            
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if parameter_type == 'weight':
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if idx_i[m] is None:
                                    idx_i[m] = torch.arange(input_size, device=v.device)
                                input_idx_i_m = idx_i[m]
                                
                                if k == output_weight_name:
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                else:
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    
                                    if self.global_fisher[k].abs().sum() > 1e-8:
                                        # ── Fisher top-k selection ─────────────────────────
                                        fisher_importance = self.global_fisher[k].sum(dim=1)
                                        if local_output_size >= output_size:
                                            output_idx_i_m = torch.arange(output_size, device=v.device)
                                        else:
                                            try:
                                                _, top_indices = torch.topk(fisher_importance, local_output_size, largest=True)
                                                output_idx_i_m = top_indices.sort()[0]
                                            except RuntimeError as e:
                                                print(f"Warning: topk failed for {k}: {e}")
                                                output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    else:
                                        # ── Fallback: FedRolex rolling ─────────────────────
                                        output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    
                                idx[m][k] = output_idx_i_m, input_idx_i_m
                                idx_i[m] = output_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            if k == output_bias_name:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
        
        elif 'resnet' in cfg['model_name']:
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if parameter_type == 'weight':
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if 'conv1' in k or 'conv2' in k:
                                    if idx_i[m] is None:
                                        idx_i[m] = torch.arange(input_size, device=v.device)
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    
                                    if self.global_fisher[k].abs().sum() > 1e-8:
                                        # ── Fisher top-k selection ─────────────────────────
                                        fisher_importance = self.global_fisher[k].view(output_size, -1).sum(dim=1)
                                        if local_output_size >= output_size:
                                            output_idx_i_m = torch.arange(output_size, device=v.device)
                                        else:
                                            try:
                                                _, top_indices = torch.topk(fisher_importance, local_output_size, largest=True)
                                                output_idx_i_m = top_indices.sort()[0]
                                            except RuntimeError as e:
                                                print(f"Warning: topk failed for {k}: {e}")
                                                output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    else:
                                        # ── Fallback: FedRolex rolling ─────────────────────
                                        output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    
                                    idx_i[m] = output_idx_i_m
                                elif 'shortcut' in k:
                                    input_idx_i_m = idx[m][k.replace('shortcut', 'conv1')][1]
                                    output_idx_i_m = idx_i[m]
                                elif 'linear' in k:
                                    input_idx_i_m = idx_i[m]
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                else:
                                    raise ValueError(f'Not valid k: {k}')
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            input_size = v.size(0)
                            if 'linear' in k:
                                input_idx_i_m = torch.arange(input_size, device=v.device)
                                idx[m][k] = input_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
        
        elif cfg['model_name'] == 'transformer':
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if 'weight' in parameter_type:
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if 'embedding' in k.split('.')[-2]:
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_input_size = int(np.ceil(input_size * scaler_rate))
                                    local_input_size = max(1, min(local_input_size, input_size))
                                    
                                    if self.global_fisher[k].abs().sum() > 1e-8:
                                        fisher_importance = self.global_fisher[k].sum(dim=0)
                                        if local_input_size >= input_size:
                                            input_idx_i_m = torch.arange(input_size, device=v.device)
                                        else:
                                            try:
                                                _, top_indices = torch.topk(fisher_importance, local_input_size, largest=True)
                                                input_idx_i_m = top_indices.sort()[0]
                                            except RuntimeError as e:
                                                print(f"Warning: topk failed for {k}: {e}")
                                                input_idx_i_m = self._rolling_output_idx(k, input_size, local_input_size, m, v.device)
                                    else:
                                        # ── Fallback: FedRolex rolling ─────────────────────
                                        input_idx_i_m = self._rolling_output_idx(k, input_size, local_input_size, m, v.device)
                                    
                                    idx_i[m] = input_idx_i_m
                                elif 'decoder' in k and 'linear2' in k:
                                    input_idx_i_m = idx_i[m]
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                elif 'linear_q' in k or 'linear_k' in k or 'linear_v' in k:
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size // cfg['transformer']['num_heads']
                                                                    * scaler_rate))
                                    output_idx_i_m = (torch.arange(output_size, device=v.device).reshape(
                                        cfg['transformer']['num_heads'], -1))[:, :local_output_size].reshape(-1)
                                    idx_i[m] = output_idx_i_m
                                else:
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    
                                    if self.global_fisher[k].abs().sum() > 1e-8:
                                        fisher_importance = self.global_fisher[k].view(output_size, -1).sum(dim=1)
                                        if local_output_size >= output_size:
                                            output_idx_i_m = torch.arange(output_size, device=v.device)
                                        else:
                                            try:
                                                _, top_indices = torch.topk(fisher_importance, local_output_size, largest=True)
                                                output_idx_i_m = top_indices.sort()[0]
                                            except RuntimeError as e:
                                                print(f"Warning: topk failed for {k}: {e}")
                                                output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    else:
                                        # ── Fallback: FedRolex rolling ─────────────────────
                                        output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    
                                    idx_i[m] = output_idx_i_m
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            input_size = v.size(0)
                            if 'decoder' in k and 'linear2' in k:
                                input_idx_i_m = torch.arange(input_size, device=v.device)
                                idx[m][k] = input_idx_i_m
                            elif 'linear_q' in k or 'linear_k' in k or 'linear_v' in k:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                                if 'linear_v' not in k:
                                    idx_i[m] = idx[m][k.replace('bias', 'weight')][1]
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
        else:
            raise ValueError(f'Not valid model name: {cfg["model_name"]}')
        
        elapsed_time = time.time() - start_time
        self.fisher_metrics['fisher_split_time'] = self.fisher_metrics.get('fisher_split_time', [])
        self.fisher_metrics['fisher_split_time'].append(elapsed_time)
        return idx

    def split_model_original(self, user_idx):
        """
        FedRolex rolling window splitting — replaces static warmup.

        Every call uses the rolling formula so that:
          - same-rate clients get different channel windows within a round
          - every client rotates through all channels across rounds
        """
        start_time = time.time()
        
        if cfg['model_name'] == 'conv':
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            output_weight_name = [k for k in self.global_parameters.keys() if 'weight' in k][-1]
            output_bias_name = [k for k in self.global_parameters.keys() if 'bias' in k][-1]
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if parameter_type == 'weight':
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if idx_i[m] is None:
                                    idx_i[m] = torch.arange(input_size, device=v.device)
                                input_idx_i_m = idx_i[m]
                                if k == output_weight_name:
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                else:
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    # ── FedRolex rolling ───────────────────────────────────
                                    output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                idx[m][k] = output_idx_i_m, input_idx_i_m
                                idx_i[m] = output_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            if k == output_bias_name:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m

        elif 'resnet' in cfg['model_name']:
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if parameter_type == 'weight':
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if 'conv1' in k or 'conv2' in k:
                                    if idx_i[m] is None:
                                        idx_i[m] = torch.arange(input_size, device=v.device)
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    # ── FedRolex rolling ───────────────────────────────────
                                    output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    idx_i[m] = output_idx_i_m
                                elif 'shortcut' in k:
                                    input_idx_i_m = idx[m][k.replace('shortcut', 'conv1')][1]
                                    output_idx_i_m = idx_i[m]
                                elif 'linear' in k:
                                    input_idx_i_m = idx_i[m]
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                else:
                                    raise ValueError(f'Not valid k: {k}')
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            input_size = v.size(0)
                            if 'linear' in k:
                                input_idx_i_m = torch.arange(input_size, device=v.device)
                                idx[m][k] = input_idx_i_m
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m

        elif cfg['model_name'] == 'transformer':
            idx_i = [None for _ in range(len(user_idx))]
            idx = [OrderedDict() for _ in range(len(user_idx))]
            for k, v in self.global_parameters.items():
                parameter_type = k.split('.')[-1]
                for m in range(len(user_idx)):
                    if 'weight' in parameter_type or 'bias' in parameter_type:
                        if 'weight' in parameter_type:
                            if v.dim() > 1:
                                input_size = v.size(1)
                                output_size = v.size(0)
                                if 'embedding' in k.split('.')[-2]:
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_input_size = int(np.ceil(input_size * scaler_rate))
                                    local_input_size = max(1, min(local_input_size, input_size))
                                    # ── FedRolex rolling ───────────────────────────────────
                                    input_idx_i_m = self._rolling_output_idx(k, input_size, local_input_size, m, v.device)
                                    idx_i[m] = input_idx_i_m
                                elif 'decoder' in k and 'linear2' in k:
                                    input_idx_i_m = idx_i[m]
                                    output_idx_i_m = torch.arange(output_size, device=v.device)
                                elif 'linear_q' in k or 'linear_k' in k or 'linear_v' in k:
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size // cfg['transformer']['num_heads']
                                                                    * scaler_rate))
                                    output_idx_i_m = (torch.arange(output_size, device=v.device).reshape(
                                        cfg['transformer']['num_heads'], -1))[:, :local_output_size].reshape(-1)
                                    idx_i[m] = output_idx_i_m
                                else:
                                    input_idx_i_m = idx_i[m]
                                    scaler_rate = self.model_rate[user_idx[m]] / cfg['global_model_rate']
                                    local_output_size = int(np.ceil(output_size * scaler_rate))
                                    local_output_size = max(1, min(local_output_size, output_size))
                                    # ── FedRolex rolling ───────────────────────────────────
                                    output_idx_i_m = self._rolling_output_idx(k, output_size, local_output_size, m, v.device)
                                    idx_i[m] = output_idx_i_m
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                        else:
                            input_size = v.size(0)
                            if 'decoder' in k and 'linear2' in k:
                                input_idx_i_m = torch.arange(input_size, device=v.device)
                                idx[m][k] = input_idx_i_m
                            elif 'linear_q' in k or 'linear_k' in k or 'linear_v' in k:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
                                if 'linear_v' not in k:
                                    idx_i[m] = idx[m][k.replace('bias', 'weight')][1]
                            else:
                                input_idx_i_m = idx_i[m]
                                idx[m][k] = input_idx_i_m
        else:
            raise ValueError(f'Not valid model name: {cfg["model_name"]}')
        
        elapsed_time = time.time() - start_time
        self.fisher_metrics['fisher_split_time'] = self.fisher_metrics.get('fisher_split_time', [])
        self.fisher_metrics['fisher_split_time'].append(elapsed_time)
        return idx

    def split_model(self, user_idx):
        """
        Dispatch to Fisher-aware or rolling splitting.

        Warmup phase  (round < fisher_warmup_rounds):
            → FedRolex rolling window  (ensures diversity even before Fisher is ready)
        Post-warmup   (Fisher populated):
            → Fisher top-k selection
        Fisher disabled (use_fisher=False):
            → FedRolex rolling window throughout
        """
        if not self.fisher_metrics['use_fisher']:
            return self.split_model_original(user_idx)
        
        fisher_available = (self.current_round >= self.fisher_warmup_rounds and
                           any(self.global_fisher[k].abs().sum() > 1e-6 
                               for k in self.global_fisher.keys()))
        
        if fisher_available:
            if not self.fisher_metrics['fisher_activated']:
                print(f"  [INFO] Fisher-aware splitting ACTIVATED at round {self.current_round}")
                self.fisher_metrics['fisher_activated'] = True
            return self.split_model_fisher_aware(user_idx)
        else:
            if self.current_round < self.fisher_warmup_rounds:
                print(f"  [INFO] Round {self.current_round}/{self.fisher_warmup_rounds}: "
                      f"Warmup — FedRolex rolling (diverse sub-model assignment)")
            return self.split_model_original(user_idx)

    def distribute(self, user_idx, global_parameters):
        """Distribute submodels to clients"""
        # Advance the round counter here so rolling window moves every round
        # regardless of whether Fisher is enabled or update_fisher_scores is called.
        self.current_round += 1
        param_idx = self.split_model(user_idx)
        local_parameters = [OrderedDict() for _ in range(len(user_idx))]
        
        for m in range(len(user_idx)):
            for k, v in global_parameters.items():
                parameter_type = k.split('.')[-1]
                if 'weight' in parameter_type or 'bias' in parameter_type:
                    if 'weight' in parameter_type and v.dim() > 1:
                        local_parameters[m][k] = v[torch.meshgrid(param_idx[m][k])].clone()
                    else:
                        local_parameters[m][k] = v[param_idx[m][k]].clone()
                else:
                    local_parameters[m][k] = v.clone()
        
        return local_parameters, param_idx

    def combine(self, local_parameters, param_idx, user_idx, fisher_scores, data_sizes):
        """Standard FedAvg aggregation (data-size weighted only)"""
        if len(local_parameters) == 0:
            print("Warning: No local parameters to combine")
            return
        
        count = OrderedDict()
        total_data_size = sum(data_sizes)
        
        if total_data_size == 0:
            print("Warning: Total data size is 0, using uniform weighting")
            total_data_size = len(local_parameters)
            data_sizes = [1] * len(local_parameters)
        
        for k, v in self.global_parameters.items():
            parameter_type = k.split('.')[-1]
            count[k] = v.new_zeros(v.size(), dtype=torch.float32, device=v.device)
            tmp_v = v.new_zeros(v.size(), dtype=torch.float32, device=v.device)
            
            for m in range(len(local_parameters)):
                weight_m = data_sizes[m] / total_data_size
                
                if k not in local_parameters[m]:
                    continue
                
                if 'weight' in parameter_type or 'bias' in parameter_type:
                    if parameter_type == 'weight' and v.dim() > 1:
                        indices = torch.meshgrid(param_idx[m][k])
                        tmp_v[indices] += local_parameters[m][k] * weight_m
                        count[k][indices] += weight_m
                    else:
                        tmp_v[param_idx[m][k]] += local_parameters[m][k] * weight_m
                        count[k][param_idx[m][k]] += weight_m
                else:
                    tmp_v += local_parameters[m][k] * weight_m
                    count[k] += weight_m
            
            mask = count[k] > 0
            tmp_v[mask] = tmp_v[mask].div_(count[k][mask])
            v[mask] = tmp_v[mask].to(v.dtype)
        
        return

    def log_metrics(self, logger, epoch):
        """Log profiling and validation metrics"""
        if len(self.fisher_metrics.get('fisher_update_time', [])) > 0:
            avg_update_time = np.mean(self.fisher_metrics['fisher_update_time'][-10:])
            avg_split_time = np.mean(self.fisher_metrics.get('fisher_split_time', [0])[-10:])
            
            logger.append({
                'Fisher-Update-Time': avg_update_time,
                'Fisher-Split-Time': avg_split_time,
                'Total-Fisher-Time': avg_update_time + avg_split_time
            }, 'profile', mean=False)

    def get_fisher_statistics(self):
        """Return statistics about Fisher scores for analysis"""
        stats = {}
        for k, v in self.global_fisher.items():
            fisher_vals = v.flatten()
            stats[k] = {
                'mean': fisher_vals.mean().item(),
                'std': fisher_vals.std().item(),
                'max': fisher_vals.max().item(),
                'min': fisher_vals.min().item(),
                'sparsity': (fisher_vals.abs() < 1e-8).float().mean().item()
            }
        return stats