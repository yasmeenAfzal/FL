import argparse
import copy
import datetime
import models
import numpy as np
import os
import shutil
import time
import torch
import torch.backends.cudnn as cudnn
from config import cfg
from data import fetch_dataset, make_data_loader, split_dataset, SplitDataset
from fed import Federation
from metrics import Metric
from utils import save, to_device, process_control, process_dataset, make_optimizer, make_scheduler, resume, collate
from logger import Logger

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
cudnn.benchmark = True
parser = argparse.ArgumentParser(description='cfg')
for k in cfg:
    exec('parser.add_argument(\'--{0}\', default=cfg[\'{0}\'], type=type(cfg[\'{0}\']))'.format(k))
parser.add_argument('--control_name', default=None, type=str)
parser.add_argument('--use_fisher_splitting', default=True, type=bool, help='Enable Fisher-aware splitting')
parser.add_argument('--use_true_fisher', default=True, type=bool, help='Use true Fisher instead of empirical')
parser.add_argument('--fisher_ema_alpha', default=0.9, type=float, help='EMA alpha for Fisher scores')
parser.add_argument('--fisher_samples', default=50, type=int, help='Number of samples for Fisher computation')
parser.add_argument('--fisher_warmup_rounds', default=5, type=int, help='Warmup rounds before using Fisher')
parser.add_argument('--analysis_mode', default='none', type=str,
                   help='Analysis mode: none, importance, or full_comparison')
parser.add_argument('--uniform_model_rate', default=None, type=float,
                   help='Set all clients to same model rate (e.g., 0.5 for 50%%). If None, uses config split mode')
parser.add_argument('--print_masks', default='none', type=str,
                   help='Binary mask verbosity: none | summary | full')
args = vars(parser.parse_args())
for k in cfg:
    cfg[k] = args[k]
if args['control_name']:
    cfg['control'] = {k: v for k, v in zip(cfg['control'].keys(), args['control_name'].split('_'))} \
        if args['control_name'] != 'None' else {}
cfg['control_name'] = '_'.join([str(cfg['control'][k]) for k in cfg['control']])
cfg['pivot_metric'] = 'Global-Accuracy'
cfg['pivot'] = -float('inf')
cfg['metric_name'] = {'train': {'Local': ['Local-Loss', 'Local-Accuracy']},
                      'test': {'Local': ['Local-Loss', 'Local-Accuracy'],
                              'Global': ['Global-Loss', 'Global-Accuracy']}}

cfg['use_fisher_splitting'] = args.get('use_fisher_splitting', True)
cfg['use_true_fisher'] = args.get('use_true_fisher', True)
cfg['fisher_ema_alpha'] = args.get('fisher_ema_alpha', 0.9)
cfg['fisher_samples'] = args.get('fisher_samples', 50)
cfg['fisher_warmup_rounds'] = args.get('fisher_warmup_rounds', 5)
cfg['analysis_mode'] = args.get('analysis_mode', 'none')
cfg['uniform_model_rate'] = args.get('uniform_model_rate', None)
cfg['print_masks'] = args.get('print_masks', 'none')


class Local:
    def __init__(self, model_rate, data_loader, label_split):
        self.model_rate = model_rate
        self.data_loader = data_loader
        self.label_split = label_split

    def train(self, local_parameters, lr, logger, compute_fisher=True):
        print(f"[DEBUG] Client training started, data_loader size: {len(self.data_loader)}")
        metric = Metric()
        model = eval('models.{}(model_rate=self.model_rate).to(cfg["device"])'.format(cfg['model_name']))
        model.load_state_dict(local_parameters)
        model.train(True)
        optimizer = make_optimizer(model, lr)

        data_size = 0

        print(f"[DEBUG] Starting local training for {cfg['num_epochs']['local']} epochs")
        for local_epoch in range(1, cfg['num_epochs']['local'] + 1):
            for i, input in enumerate(self.data_loader):
                if i == 0:
                    print(f"[DEBUG] Epoch {local_epoch}, first batch processed")
                input = collate(input)
                data_size += input['img'].size(0)
                input['label_split'] = torch.tensor(self.label_split)
                input = to_device(input, cfg['device'])
                optimizer.zero_grad()
                output = model(input)
                output['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                evaluation = metric.evaluate(cfg['metric_name']['train']['Local'], input, output)
                logger.append(evaluation, 'train', n=input['img'].size(0))

        print(f"[DEBUG] Local training complete. Starting Fisher computation...")

        fisher_dict = {}
        if compute_fisher:
            model.eval()

            num_samples = 0
            max_fisher_samples = min(cfg.get('fisher_samples', 50), len(self.data_loader))
            print(f"[DEBUG] Fisher samples: {max_fisher_samples}")

            for name, param in model.named_parameters():
                if param.requires_grad:
                    fisher_dict[name] = torch.zeros_like(param.data)

            use_true_fisher = cfg.get('use_true_fisher', True)
            print(f"[DEBUG] Use true Fisher: {use_true_fisher}")

            for i, input in enumerate(self.data_loader):
                if i >= max_fisher_samples:
                    break
                if i % 10 == 0:
                    print(f"[DEBUG] Fisher iteration {i}/{max_fisher_samples}")

                model.zero_grad()
                input = collate(input)
                input['label_split'] = torch.tensor(self.label_split)
                input = to_device(input, cfg['device'])
                output = model(input)
                batch_size = input['img'].size(0)

                if 'score' in output:
                    log_probs = torch.log_softmax(output['score'], dim=1)
                    if use_true_fisher:
                        with torch.no_grad():
                            probs = torch.softmax(output['score'], dim=1)
                        try:
                            sampled_labels = torch.multinomial(probs, num_samples=1).squeeze(-1)
                        except Exception as e:
                            print(f"[ERROR] Multinomial sampling failed: {e}")
                            sampled_labels = input['label']
                        loss = torch.nn.functional.nll_loss(log_probs, sampled_labels, reduction='sum')
                    else:
                        loss = torch.nn.functional.nll_loss(log_probs, input['label'], reduction='sum')
                else:
                    loss = output['loss']
                    if loss.dim() > 0:
                        loss = loss.sum()

                loss.backward()
                num_samples += batch_size

                for name, param in model.named_parameters():
                    if param.grad is not None and name in fisher_dict:
                        fisher_dict[name].add_(param.grad.data.pow(2))

            print(f"[DEBUG] Fisher computation complete. Normalizing...")

            if num_samples > 0:
                for name in fisher_dict:
                    fisher_dict[name].div_(num_samples)
                    if fisher_dict[name].dim() > 1:
                        ch_scores = fisher_dict[name].view(fisher_dict[name].size(0), -1).sum(dim=1)
                        ch_min, ch_max = ch_scores.min(), ch_scores.max()
                        if ch_max - ch_min > 1e-10:
                            ch_norm = (ch_scores - ch_min) / (ch_max - ch_min)
                        else:
                            ch_norm = torch.ones(ch_scores.size(0), device=ch_scores.device)
                        shape = [-1] + [1] * (fisher_dict[name].dim() - 1)
                        fisher_dict[name] = ch_norm.view(shape).expand_as(fisher_dict[name]).clone()
                    else:
                        f = fisher_dict[name]
                        fmin, fmax = f.min(), f.max()
                        if fmax - fmin > 1e-10:
                            fisher_dict[name] = (f - fmin) / (fmax - fmin)
                        else:
                            fisher_dict[name].fill_(1.0)
            else:
                for name in fisher_dict:
                    fisher_dict[name].fill_(1.0)

            print(f"[DEBUG] Fisher normalization complete")

        print(f"[DEBUG] Client training finished, returning results")
        return model.state_dict(), fisher_dict, data_size


def log_masks(user_idx, param_idx, federation, epoch):
    """
    Print per-client channel selection masks.
    --print_masks none     -> silent
    --print_masks summary  -> one line per layer showing selected/total + bit string
    --print_masks full     -> summary + F-ratio (Fisher importance of selected vs all)
    """
    mode = cfg.get('print_masks', 'none')
    if mode == 'none':
        return

    using_fisher = federation.fisher_metrics.get('fisher_activated', False)
    # ── FIX [6]: label correctly reflects rolling during warmup ───────────────
    if using_fisher:
        split_mode = 'Fisher-aware'
    elif federation.fisher_metrics.get('use_fisher', True):
        split_mode = f'FedRolex rolling (warmup {federation.current_round}/{federation.fisher_warmup_rounds})'
    else:
        split_mode = 'FedRolex rolling'

    print(f"\n{'='*90}")
    print(f"[MASKS] Epoch {epoch}  |  Split: {split_mode}")
    print(f"  Format: <layer> [selected/global_channels] <bits>  (1=selected  0=not selected)")
    if mode == 'full':
        print(f"  F-ratio = mean Fisher of selected channels / mean of all channels (>1.0 = good)")
    print(f"{'='*90}")

    for m, uid in enumerate(user_idx):
        rate = federation.model_rate[uid]
        pct = rate * 100
        print(f"\n  Client {uid}  (model_rate={rate:.3f}  |  selects {pct:.0f}% of true full model)")

        for k, idx_val in param_idx[m].items():
            if k not in federation.global_parameters:
                continue
            v = federation.global_parameters[k]
            if 'weight' not in k.split('.')[-1] or v.dim() <= 1:
                continue

            global_out = v.size(0)
            output_weight_names = [kk for kk in federation.global_parameters.keys() if 'weight' in kk]
            is_last_weight = (k == output_weight_names[-1])
            if is_last_weight:
                true_full_out = global_out
            else:
                true_full_out = round(global_out / cfg['global_model_rate'])

            bits = ['0'] * true_full_out
            if isinstance(idx_val, tuple):
                out_idx = idx_val[0]
            else:
                out_idx = idx_val
            for i in out_idx.cpu().tolist():
                if i < true_full_out:
                    bits[i] = '1'
            bit_str = ''.join(bits)
            n_sel = bit_str.count('1')
            label = f"[{n_sel}/{true_full_out}]"
            is_classifier = (n_sel == true_full_out)
            classifier_note = '  [classifier: always full]' if is_classifier else ''

            fratio_str = ''
            if mode == 'full' and not is_classifier:
                f = federation.global_fisher.get(k)
                if f is not None and f.abs().sum() > 1e-8 and f.dim() > 1:
                    fi = f.view(global_out, -1).sum(dim=1)
                    sel_mean = fi[out_idx].mean().item()
                    all_mean = fi.mean().item()
                    ratio = sel_mean / (all_mean + 1e-10)
                    fratio_str = f'  F-ratio={ratio:.2f}x'

            print(f"    {k:<50} {label:<12}  {bit_str}{fratio_str}{classifier_note}")

    print(f"\n{'='*90}\n")


def make_local(dataset, data_split, label_split, federation, global_parameters):
    num_users = int(cfg['control']['num_users'])
    frac = float(cfg['control']['frac'])

    num_active_users = int(np.ceil(frac * num_users))
    user_idx = torch.arange(num_users)[torch.randperm(num_users)[:num_active_users]].tolist()

    local_parameters, param_idx = federation.distribute(user_idx, global_parameters)

    local = [None for _ in range(num_active_users)]

    for m in range(num_active_users):
        model_rate_m = federation.model_rate[user_idx[m]]
        data_loader_m = make_data_loader({'train': SplitDataset(dataset, data_split[user_idx[m]])})['train']
        local[m] = Local(model_rate_m, data_loader_m, label_split[user_idx[m]])

    # ── FIX [2]: removed redundant data_sizes list — actual sizes come back
    #    from local[m].train() as local_data_sizes[m] and are used throughout.
    #    The static split sizes from here were never used after this return.
    return local, local_parameters, user_idx, param_idx


def stats(dataset, model):
    with torch.no_grad():
        test_model = eval('models.{}(model_rate=cfg["global_model_rate"], track=True).to(cfg["device"])'
                          .format(cfg['model_name']))
        test_model.load_state_dict(model.state_dict(), strict=False)
        data_loader = make_data_loader({'train': dataset})['train']
        test_model.train(True)
        for i, input in enumerate(data_loader):
            input = collate(input)
            input = to_device(input, cfg['device'])
            test_model(input)
    return test_model


def test(dataset, data_split, label_split, model, logger, epoch):
    with torch.no_grad():
        metric = Metric()
        model.train(False)
        num_users = len(data_split)
        for m in range(num_users):
            data_loader = make_data_loader({'test': SplitDataset(dataset, data_split[m])})['test']
            for i, input in enumerate(data_loader):
                input = collate(input)
                input_size = input['img'].size(0)
                input['label_split'] = torch.tensor(label_split[m])
                input = to_device(input, cfg['device'])
                output = model(input)
                output['loss'] = output['loss'].mean() if cfg['world_size'] > 1 else output['loss']
                evaluation = metric.evaluate(cfg['metric_name']['test']['Local'], input, output)
                logger.append(evaluation, 'test', input_size)
        data_loader = make_data_loader({'test': dataset})['test']
        for i, input in enumerate(data_loader):
            input = collate(input)
            input_size = input['img'].size(0)
            input = to_device(input, cfg['device'])
            output = model(input)
            output['loss'] = output['loss'].mean() if cfg['world_size'] > 1 else output['loss']
            evaluation = metric.evaluate(cfg['metric_name']['test']['Global'], input, output)
            logger.append(evaluation, 'test', input_size)
        info = {'info': ['Model: {}'.format(cfg['model_tag']),
                         'Test Epoch: {}({:.0f}%)'.format(epoch, 100.)]}
        logger.append(info, 'test', mean=False)
        logger.write('test', cfg['metric_name']['test']['Local'] + cfg['metric_name']['test']['Global'])
    return


def train(dataset, data_split, label_split, federation, global_model, optimizer, logger, epoch):
    print(f"\n{'='*80}")
    print(f"[EPOCH {epoch}] Starting training  (federation round {federation.current_round})")
    print(f"{'='*80}")

    global_model.load_state_dict(federation.global_parameters)
    global_model.train(True)

    print(f"[EPOCH {epoch}] Creating local clients...")
    # ── FIX [2]: make_local no longer returns data_sizes — actual sizes come
    #    from local[m].train() so there is a single source of truth.
    local, local_parameters, user_idx, param_idx = make_local(
        dataset, data_split, label_split, federation, global_model.state_dict()
    )

    num_active_users = len(local)
    print(f"[EPOCH {epoch}] Active users: {num_active_users}")

    lr = optimizer.param_groups[0]['lr']
    processed_local_parameters = [None for _ in range(num_active_users)]
    fisher_scores = [None for _ in range(num_active_users)]
    local_data_sizes = [None for _ in range(num_active_users)]

    # Print masks AFTER distribute() so current_round is already incremented
    # and the displayed mask matches what was actually sent to clients.
    log_masks(user_idx, param_idx, federation, epoch)

    for m in range(num_active_users):
        print(f"\n[EPOCH {epoch}] Training client {m+1}/{num_active_users} (uid={user_idx[m]})")
        start_time = time.time()
        processed_local_parameters[m], fisher_scores[m], local_data_sizes[m] = local[m].train(
            local_parameters[m], lr, logger
        )
        elapsed = time.time() - start_time
        print(f"[EPOCH {epoch}] Client {m+1} finished in {elapsed:.2f}s  "
              f"(data_size={local_data_sizes[m]})")

    print(f"\n[EPOCH {epoch}] Updating Fisher scores...")
    # update_fisher_scores also increments self.current_round → must be called
    # before the next distribute() so the rolling window advances correctly.
    federation.update_fisher_scores(user_idx, fisher_scores, param_idx, local_data_sizes)

    print(f"[EPOCH {epoch}] Combining parameters...")
    federation.combine(processed_local_parameters, param_idx, user_idx, fisher_scores, local_data_sizes)

    print(f"[EPOCH {epoch}] Updating client data sizes...")
    federation.update_client_data_sizes(user_idx, local_data_sizes)

    global_model.load_state_dict(federation.global_parameters)
    print(f"[EPOCH {epoch}] Training complete  "
          f"(federation round now {federation.current_round})\n")
    return


def analyze_fisher_importance(federation, global_model, dataset, data_split, label_split, epoch):
    print(f"\n{'='*80}")
    print(f"Fisher Importance Analysis - Epoch {epoch}")
    print(f"{'='*80}\n")

    results = {
        'overlap_scores': [],
        'fisher_performance': [],
        'random_performance': [],
        'layer_analysis': {}
    }

    has_fisher = any(federation.global_fisher[k].abs().sum() > 1e-8
                     for k in federation.global_fisher.keys())
    if not has_fisher:
        print("No Fisher information accumulated yet. Skipping analysis.")
        return results

    weight_keys = [k for k in federation.global_fisher.keys()
                   if 'weight' in k and 'linear' not in k][:3]
    if len(weight_keys) == 0:
        print("No suitable weight layers found for analysis.")
        return results

    for layer_name in weight_keys:
        fisher_scores_layer = federation.global_fisher[layer_name]
        if fisher_scores_layer.abs().sum() < 1e-8 or fisher_scores_layer.dim() <= 1:
            continue

        filter_importance = fisher_scores_layer.view(fisher_scores_layer.size(0), -1).sum(dim=1)
        num_filters = filter_importance.size(0)
        k = max(1, min(num_filters // 4, num_filters))

        if k < 2 or num_filters < 2:
            print(f"Layer {layer_name}: Too few filters ({num_filters}) for analysis")
            continue

        try:
            _, fisher_top_k = torch.topk(filter_importance, k)
            fisher_indices = set(fisher_top_k.cpu().numpy())
            random_indices = set(np.random.choice(num_filters, k, replace=False))
            overlap = len(fisher_indices & random_indices) / k
            results['overlap_scores'].append(overlap)
            total_fisher = filter_importance.sum()
            top_k_fisher = filter_importance[fisher_top_k].sum()
            concentration = (top_k_fisher / total_fisher).item() if total_fisher > 0 else 0
        except RuntimeError as e:
            print(f"  Error in topk for {layer_name}: {e}")
            continue

        mean_val = filter_importance.mean().item()
        std_val = filter_importance.std().item()
        results['layer_analysis'][layer_name] = {
            'num_filters': num_filters, 'top_k': k,
            'overlap_with_random': overlap, 'fisher_concentration': concentration,
            'max_importance': filter_importance.max().item(),
            'min_importance': filter_importance.min().item(),
            'mean_importance': mean_val, 'std_importance': std_val
        }

        print(f"\nLayer: {layer_name}")
        print(f"  Total filters: {num_filters}, Analyzing top {k}")
        print(f"  Overlap with random: {overlap:.2%}")
        print(f"  Fisher concentration in top-{k}: {concentration:.2%}")
        print(f"  Importance range: [{filter_importance.min():.6f}, {filter_importance.max():.6f}]")
        if abs(mean_val) > 1e-8:
            print(f"  Importance std/mean: {std_val/mean_val:.4f}")
        else:
            print(f"  Importance std/mean: N/A (mean near zero)")

    if len(results['overlap_scores']) > 0:
        avg_overlap = np.mean(results['overlap_scores'])
        print(f"\n{'='*80}")
        print(f"Summary: Average overlap with random: {avg_overlap:.2%}")
        if avg_overlap < 0.30:
            print(f"  Fisher is selecting DIFFERENT neurons than random (good!)")
        else:
            print(f"  Fisher selection similar to random (Fisher may not be helping)")
        print(f"{'='*80}\n")

    return results


def analyze_and_visualize_results(checkpoint_path, output_dir='fisher_analysis'):
    import matplotlib.pyplot as plt
    print(f"\nGenerating Fisher analysis from {checkpoint_path}...")
    os.makedirs(output_dir, exist_ok=True)
    checkpoint = torch.load(checkpoint_path)
    cfg_data = checkpoint.get('cfg', {})
    report_path = os.path.join(output_dir, 'performance_report.txt')
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("Fisher-Aware HeteroFL Analysis Report\n")
        f.write("="*80 + "\n\n")
        f.write("Configuration:\n")
        for key in ['model_name', 'data_name', 'num_users', 'fisher_ema_alpha',
                    'fisher_samples', 'use_fisher_splitting', 'use_true_fisher']:
            f.write(f"  {key}: {cfg_data.get(key, 'N/A')}\n")
        f.write(f"  global_epochs: {cfg_data.get('num_epochs', {}).get('global', 'N/A')}\n")
    print(f"Report saved to {report_path}")
    return output_dir


def runExperiment():
    seed = int(cfg['model_tag'].split('_')[0])
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    try:
        dataset = fetch_dataset(cfg['data_name'], cfg['subset'])
        process_dataset(dataset)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

    model = eval('models.{}(model_rate=cfg["global_model_rate"]).to(cfg["device"])'.format(cfg['model_name']))
    optimizer = make_optimizer(model, cfg['lr'])
    scheduler = make_scheduler(optimizer)

    if cfg['resume_mode'] == 1:
        last_epoch, data_split, label_split, model, optimizer, scheduler, logger = resume(
            model, cfg['model_tag'], optimizer, scheduler)
    elif cfg['resume_mode'] == 2:
        last_epoch = 1
        _, data_split, label_split, model, _, _, _ = resume(model, cfg['model_tag'])
        logger_path = os.path.join('output', 'runs', '{}'.format(cfg['model_tag']))
        logger = Logger(logger_path)
    else:
        last_epoch = 1
        data_split, label_split = split_dataset(dataset, cfg['num_users'], cfg['data_split_mode'])
        logger_path = os.path.join('output', 'runs', 'train_{}'.format(cfg['model_tag']))
        logger = Logger(logger_path)

    if data_split is None:
        data_split, label_split = split_dataset(dataset, cfg['num_users'], cfg['data_split_mode'])

    global_parameters = model.state_dict()
    federation = Federation(global_parameters, cfg['model_rate'], label_split)

    # ── FIX [5]: sync current_round to epoch so rolling window and Fisher
    #    warmup are not reset when resuming from a checkpoint.
    #    current_round = last_epoch - 1 because epoch starts at 1 but
    #    current_round starts at 0, and update_fisher_scores() will increment
    #    it to last_epoch at the end of the first resumed training step.
    if last_epoch > 1:
        federation.current_round = last_epoch - 1
        print(f"[INFO] Resumed from epoch {last_epoch}: "
              f"federation.current_round set to {federation.current_round}")

    if cfg.get('uniform_model_rate') is not None:
        uniform_rate = cfg['uniform_model_rate']
        federation.model_rate = np.ones(cfg['num_users']) * uniform_rate
        print(f"\n{'='*80}")
        print(f"[INFO] UNIFORM MODEL RATE OVERRIDE")
        print(f"[INFO] All {cfg['num_users']} clients set to model rate = {uniform_rate:.4f}")
        print(f"[INFO] Each client will have {int(uniform_rate * 100)}% of global model parameters")
        print(f"{'='*80}\n")

    importance_analysis_results = []

    for epoch in range(last_epoch, cfg['num_epochs']['global'] + 1):
        try:
            logger.safe(True)

            train(dataset['train'], data_split['train'], label_split, federation,
                  model, optimizer, logger, epoch)
            test_model = stats(dataset['train'], model)
            test(dataset['test'], data_split['test'], label_split, test_model, logger, epoch)

            if cfg['analysis_mode'] == 'importance' and epoch % 10 == 0:
                try:
                    analysis = analyze_fisher_importance(
                        federation, model, dataset, data_split, label_split, epoch)
                    importance_analysis_results.append({'epoch': epoch, 'analysis': analysis})
                except Exception as e:
                    print(f"Warning: Fisher analysis failed at epoch {epoch}: {e}")

            if epoch % 10 == 0:
                try:
                    fisher_stats = federation.get_fisher_statistics()
                    print(f"\n=== Fisher Statistics at Epoch {epoch} ===")
                    for k, stats_dict in list(fisher_stats.items())[:3]:
                        print(f"{k}: mean={stats_dict['mean']:.6f}, "
                              f"std={stats_dict['std']:.6f}, "
                              f"sparsity={stats_dict['sparsity']:.2%}")
                except Exception as e:
                    print(f"Warning: Could not compute Fisher statistics: {e}")

            if cfg['scheduler_name'] == 'ReduceLROnPlateau':
                scheduler.step(metrics=logger.mean['train/{}'.format(cfg['pivot_metric'])])
            else:
                scheduler.step()

            logger.safe(False)
            save_result = {
                'cfg': cfg,
                'epoch': epoch + 1,
                'data_split': data_split,
                'label_split': label_split,
                'model_dict': model.state_dict(),
                'optimizer_dict': optimizer.state_dict(),
                'scheduler_dict': scheduler.state_dict(),
                'logger': logger,
                'importance_analysis': importance_analysis_results,
                # ── FIX [5]: persist current_round so resume restores it ─────
                'federation_round': federation.current_round,
            }
            save(save_result, './output/model/{}_checkpoint.pt'.format(cfg['model_tag']))
            if cfg['pivot'] < logger.mean['test/{}'.format(cfg['pivot_metric'])]:
                cfg['pivot'] = logger.mean['test/{}'.format(cfg['pivot_metric'])]
                shutil.copy('./output/model/{}_checkpoint.pt'.format(cfg['model_tag']),
                            './output/model/{}_best.pt'.format(cfg['model_tag']))
            logger.reset()

        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
            logger.safe(False)
            raise
        except Exception as e:
            print(f"\nError in epoch {epoch}: {e}")
            import traceback
            traceback.print_exc()
            logger.safe(False)
            raise

    logger.safe(False)
    return


def main():
    process_control()
    seeds = list(range(cfg['init_seed'], cfg['init_seed'] + cfg['num_experiments']))
    for i in range(cfg['num_experiments']):
        model_tag_list = [str(seeds[i]), cfg['data_name'], cfg['subset'],
                          cfg['model_name'], cfg['control_name']]
        cfg['model_tag'] = '_'.join([x for x in model_tag_list if x])
        print('Experiment: {}'.format(cfg['model_tag']))
        runExperiment()
    return


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'analyze':
        if len(sys.argv) < 3:
            print("Usage: python train_classifier_fed.py analyze <checkpoint_path> [output_dir]")
            sys.exit(1)
        checkpoint_path = sys.argv[2]
        output_dir = sys.argv[3] if len(sys.argv) > 3 else 'fisher_analysis'
        analyze_and_visualize_results(checkpoint_path, output_dir)
    else:
        main()