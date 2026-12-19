import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from model import gaussian_diffusion as gd
from model.respace import SpacedDiffusion, space_timesteps


def setup_distributed(device_name):
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if device_name == 'cuda':
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device('cpu')
    if world_size > 1:
        dist.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo', init_method='env://')
    return device, rank, world_size


def barrier():
    if dist.is_initialized():
        dist.barrier()


def load_config(path):
    with open(path) as handle:
        config = yaml.safe_load(handle)
    model = config['model']
    levels = len(model['channel_mult'].split(',')) if isinstance(model['channel_mult'], str) else len(model['channel_mult'])
    if model['dims'] != 3 or model['in_channels'] != 14 or model['out_channels'] != 28 or not model['unconditional_gen']:
        raise ValueError('Expected an unconditional 3D model with 14 input and 28 output channels')
    if model['image_size'] < 2 or model['image_size'] % (2 ** (levels - 1)):
        raise ValueError('image_size must be divisible by the U-Net downsampling factor')
    if model['precision'] != '32':
        raise ValueError('Keep model precision at 32 and configure AMP in training.precision')
    return config


def create_diffusion(config):
    # Match the unconditional GaussianCube training objective.
    if config['predict_type'] != 'xstart' or not config['learn_sigma'] or config['use_kl']:
        raise ValueError('Expected xstart prediction with learned variance and MSE loss')
    steps = config['steps']
    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, [steps]),
        betas=gd.get_named_beta_schedule(config['noise_schedule'], steps),
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.LEARNED_RANGE,
        loss_type=gd.LossType.RESCALED_MSE if config['rescale_learned_sigmas'] else gd.LossType.MSE,
        rescale_timesteps=config['rescale_timesteps'],
    )


def save_checkpoint(path, state):
    path = Path(path)
    # if path.exists():
    #     raise FileExistsError(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
