import argparse
import math
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from common import barrier, create_diffusion, setup_distributed
from model.unet import UNetModel
from model.dpmsolver import DPM_Solver, NoiseScheduleVP, model_wrapper


def parse_args():
    parser = argparse.ArgumentParser(description='Generate GaussianCube volumes from a local checkpoint')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--sampling-steps', type=int, default=300)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--raw-model', action='store_true', help='Use model weights instead of EMA')
    parser.add_argument('--export-ply', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--render-video', action='store_true')
    parser.add_argument('--views', type=int, default=60)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--camera-distance', type=float, default=1.8)
    parser.add_argument('--fov', type=float, default=math.degrees(0.8575560450553894))
    parser.add_argument('--elevation', type=float, default=30.0)
    return parser.parse_args()


@torch.no_grad()
def generate(args, distributed=None):
    device, rank, world_size = setup_distributed(args.device) if distributed is None else distributed
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = UNetModel(**config['model']).to(device).eval()
    model.load_state_dict(checkpoint['model' if args.raw_model else 'ema'])
    mean, std = checkpoint['mean'], checkpoint['std']
    del checkpoint
    generate_samples(args, model, config, mean, std, device, rank, world_size)


@torch.no_grad()
def generate_samples(args, model, config, mean, std, device, rank, world_size):
    if args.num_samples < 1 or args.sampling_steps < 3 or not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError('Require positive sample count, at least 3 solver steps and finite nonnegative temperature')
    do_render = args.render or args.render_video
    if do_render and (args.device != 'cuda' or args.views <= 0 or args.resolution <= 0 or not 0 < args.fov < 180 or not -90 < args.elevation < 90 or not math.isfinite(args.camera_distance) or args.camera_distance <= 0):
        raise ValueError('Rendering requires CUDA and valid turntable parameters')
    k = config['model']['image_size']
    if mean.shape != (k, k, k, 14) or std.shape != mean.shape or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError('Checkpoint statistics do not match the cube representation')
    bound = config['data']['bound']
    diffusion = create_diffusion(config['diffusion'])
    noise_schedule = NoiseScheduleVP(schedule='discrete', betas=torch.from_numpy(diffusion.betas).to(device))
    model_fn = model_wrapper(model, noise_schedule, model_type='x_start', guidance_type='uncond')
    solver = DPM_Solver(model_fn, noise_schedule, algorithm_type='dpmsolver++')
    output = args.output_dir
    if rank == 0:
        # if output.exists() and any(output.iterdir()):
        #     raise FileExistsError(f'Output directory is not empty: {output}')
        (output / 'volume_act').mkdir(parents=True, exist_ok=True)
        if args.export_ply:
            (output / 'ply').mkdir(exist_ok=True)
        torch.save(mean, output / 'mean_volume_act.pt')
        torch.save(std, output / 'std_volume_act.pt')
        (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        metadata = vars(args).copy()
        metadata.update(checkpoint=str(args.checkpoint.resolve()), output_dir=str(output.resolve()), bound=bound)
        (output / 'inference.yaml').write_text(yaml.safe_dump(metadata, sort_keys=False))
    barrier()
    mean, std = mean.float().to(device), std.float().to(device)
    for index in range(rank, args.num_samples, world_size):
        generator = torch.Generator(device=device).manual_seed(args.seed + index)
        noise = torch.randn((1, 14, k, k, k), device=device, generator=generator) * args.temperature
        sample = solver.sample(noise, steps=args.sampling_steps, t_start=1.0, t_end=1 / config['diffusion']['steps'],
                               order=3, skip_type='time_uniform', method='multistep')
        volume = sample[0].permute(1, 2, 3, 0) * std + mean
        if not torch.isfinite(volume).all():
            raise FloatingPointError(f'Nonfinite generated cube {index}')
        name = f'sample_{index:06d}'
        torch.save(volume.contiguous().cpu(), output / 'volume_act' / f'{name}.pt')
        if args.export_ply:
            from render import export_ply
            export_ply(volume, bound, output / 'ply' / f'{name}.ply')
        if do_render:
            from render import render_turntable
            render_turntable(volume, bound, output, name, args.views, args.resolution, args.camera_distance,
                             args.fov, args.elevation, args.render_video)
        print(f'Rank {rank}: generated {name}', flush=True)
    barrier()


if __name__ == '__main__':
    try:
        generate(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
