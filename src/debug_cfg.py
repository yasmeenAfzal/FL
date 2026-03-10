import argparse
from config import cfg

parser = argparse.ArgumentParser()
for k in cfg:
    exec('parser.add_argument(\'--{0}\', default=cfg[\'{0}\'], type=type(cfg[\'{0}\']))'.format(k))
parser.add_argument('--control_name', default=None, type=str)
parser.add_argument('--use_fisher_splitting', default=True, type=bool)
parser.add_argument('--print_masks', default='none', type=str)
parser.add_argument('--uniform_model_rate', default=None, type=float)
args = vars(parser.parse_args())
for k in cfg:
    cfg[k] = args[k]
if args['control_name']:
    cfg['control'] = {k: v for k, v in zip(cfg['control'].keys(), args['control_name'].split('_'))}

print('1. AFTER arg parse, global_model_rate:', cfg['global_model_rate'])
print('   control:', cfg['control'])

from utils import process_control
process_control()

print('2. AFTER process_control, global_model_rate:', cfg['global_model_rate'])
print()
print('Rate-related cfg:')
for k, v in cfg.items():
    if any(x in k.lower() for x in ['rate', 'model_mode', 'model_split']):
        print(f'  {k}: {v}')