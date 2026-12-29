import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from common import create_diffusion
from dataset import normalize
from evaluation import rgb_bytes
from image_loss import load_image, read_colmap_views
from model.unet import UNetModel
from render import render_cameras


def scene_seed(scene, seed, draw=None):
    key = f'{seed}:{scene}' if draw is None else f'{seed}:{scene}:{draw}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def uint8_psnr(rendered, target):
    mse = ((rendered.float() - target.float()) / 255).square().mean(dim=(-3, -2, -1))
    return -10 * mse.clamp_min(1e-12).log10()


def load_clean(scene, config, mean, std, device):
    path = Path(config['data']['root']) / 'volume_act' / f'{scene}.pt'
    volume = torch.load(path, map_location='cpu', weights_only=True)
    safe_std = torch.where(std > 0, std, 1.0)
    return normalize(volume, mean, safe_std, config['data']['clip_input']).to(device)


def prepare_views(cameras, device):
    widths = {(width, height) for _, _, _, width, height in cameras}
    if len(widths) != 1:
        raise ValueError(f'Expected one image size for a scene, found {widths}')
    width, height = widths.pop()
    views = torch.stack([view for _, view, _, _, _ in cameras]).to(device)
    intrinsics = torch.stack([K for _, _, K, _, _ in cameras]).to(device)
    targets = torch.stack([rgb_bytes(load_image(path, width, height)) for path, *_ in cameras]).to(device)
    return views, intrinsics, width, height, targets


@torch.no_grad()
def sweep_run(args, run, name, step, writer):
    checkpoint_path = run / f'checkpoint_{step:06d}.pt'
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=True, mmap=True)
    config = checkpoint['config']
    if checkpoint['step'] != step:
        raise ValueError(f'Checkpoint step differs from its filename: {checkpoint_path}')
    device = torch.device('cuda')
    model = UNetModel(**config['model']).to(device).eval()
    model.load_state_dict(checkpoint['ema'])
    mean, std = checkpoint['mean'].float(), checkpoint['std'].float()
    del checkpoint
    gpu_mean, gpu_std = mean.to(device), std.to(device)
    diffusion = create_diffusion(config['diffusion'])
    precision = config['training']['precision']
    base = Path(config['image_loss']['image_root'])
    train = (run / 'train.txt').read_text().split()
    test = (run / 'test.txt').read_text().split()
    if len(set(train + test)) != len(train) + len(test):
        raise ValueError(f'Expected disjoint train and test scene lists: {run}')
    angles = np.linspace(0, 1, args.timesteps) ** 2
    levels = np.unique(np.rint(angles * (diffusion.num_timesteps - 1)).astype(int)).tolist()
    chosen = random.Random(args.seed).sample(sorted(train), min(args.scene_limit, len(train)))

    def predict(x, t, **kwargs):
        with torch.autocast('cuda', dtype=torch.float16 if precision == 'fp16' else torch.bfloat16,
                            enabled=precision != 'fp32'):
            return model(x, t, **kwargs)

    def render(volume, views, intrinsics, width, height):
        volume = volume.float().permute(1, 2, 3, 0) * gpu_std + gpu_mean
        rendered = render_cameras(volume, config['data']['bound'], views, intrinsics, width, height)
        if not torch.isfinite(rendered).all():
            raise FloatingPointError('Nonfinite RGB from one-step sweep')
        return rgb_bytes(rendered)

    if args.verify_saved:
        scene = test[0]
        directory = run / f'test_{step:06d}' / 'render_images' / scene
        meta = json.loads((directory / 'metadata.json').read_text())
        seed = scene_seed(scene, 42)
        generator = torch.Generator(device=device).manual_seed(seed)
        t = torch.randint(diffusion.num_timesteps, (1,), device=device, generator=generator)
        if t.item() != meta['timestep'] or seed != meta['noise_seed']:
            raise ValueError(f'Saved evaluation seed or timestep differs: {directory}')
        clean = load_clean(scene, config, mean, std, device)
        noise = torch.randn((1, *clean.shape), device=device, generator=generator)
        camera = next(camera for camera in read_colmap_views(base / scene)
                      if camera[0].relative_to(base / scene).as_posix() == meta['camera'])
        views, intrinsics, width, height, targets = prepare_views([camera], device)
        _, prediction = diffusion.training_losses(predict, clean[None], t, noise=noise)
        for saved_name, pixels in (
                ('noisy.png', render(prediction['x_t'][0], views, intrinsics, width, height)[0]),
                ('prediction.png', render(prediction['model_output'][0], views, intrinsics, width, height)[0]),
                ('ground_truth.png', targets[0])):
            with Image.open(directory / saved_name) as image:
                saved = np.array(image.convert('RGB'), dtype=np.int16)
            difference = np.abs(pixels.permute(1, 2, 0).cpu().numpy().astype(np.int16) - saved)
            if difference.mean() > .5:
                raise ValueError(f'Saved one-step image differs by {difference.mean():.3f} RGB levels: {saved_name}')
            print(f'Verified {name}/{scene}/{saved_name}: {difference.mean():.3f} mean RGB levels', flush=True)

    for split, scenes in (('train', sorted(chosen)), ('test', sorted(test)[:args.test_limit])):
        for scene in tqdm(scenes, desc=f'{name} {split}', unit='chair'):
            clean = load_clean(scene, config, mean, std, device)
            scene_dir = base / scene
            rng = random.Random(scene_seed(scene, args.seed))
            cameras = rng.sample(sorted(read_colmap_views(scene_dir), key=lambda entry: entry[0]), args.views)
            views, intrinsics, width, height, targets = prepare_views(cameras, device)
            names = [camera[0].relative_to(scene_dir).as_posix() for camera in cameras]
            for draw in range(args.draws):
                generator = torch.Generator(device=device).manual_seed(scene_seed(scene, args.seed, draw))
                eps = torch.randn(clean.shape, device=device, generator=generator)
                for offset in range(0, len(levels), args.batch_size):
                    batch_levels = levels[offset:offset + args.batch_size]
                    t = torch.tensor(batch_levels, device=device)
                    batch_shape = (len(t), *clean.shape)
                    _, prediction = diffusion.training_losses(predict, clean.expand(batch_shape), t,
                                                               noise=eps.expand(batch_shape))
                    psnrs = []
                    for noisy, denoised in zip(prediction['x_t'], prediction['model_output']):
                        x = uint8_psnr(render(noisy, views, intrinsics, width, height), targets)
                        y = uint8_psnr(render(denoised, views, intrinsics, width, height), targets)
                        psnrs.append(torch.stack((x, y), dim=1))
                    for timestep, values in zip(batch_levels, torch.stack(psnrs).cpu().tolist()):
                        for camera, (x, y) in zip(names, values):
                            writer.writerow((name, step, len(train), split, scene, camera, draw, timestep, x, y))


def main():
    from plot_generalization import FINAL_STEPS, OUTPUT, PREFIX, RUNS

    parser = argparse.ArgumentParser(description='Measure one-step denoising PSNR against original ShapeNet RGB')
    parser.add_argument('--run-prefix', default=PREFIX)
    parser.add_argument('--runs', nargs='+', choices=RUNS, default=RUNS)
    parser.add_argument('--output', type=Path, default=OUTPUT / 'psnr_samples.csv')
    parser.add_argument('--scene-limit', type=int, default=67)
    parser.add_argument('--test-limit', type=int)
    parser.add_argument('--timesteps', type=int, default=33)
    parser.add_argument('--views', type=int, default=2)
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--verify-saved', action='store_true')
    args = parser.parse_args()
    if min(args.scene_limit, args.timesteps, args.views, args.draws, args.batch_size) < 1:
        parser.error('Scene limit, timesteps, views, noise draws, and batch size must be positive')
    if args.test_limit is not None and args.test_limit < 1:
        parser.error('--test-limit must be positive')
    if not torch.cuda.is_available():
        parser.error('CUDA is required to run the PSNR sweep')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', newline='', dir=args.output.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file)
            writer.writerow(('run', 'step', 'training_chairs', 'split', 'scene', 'camera', 'draw',
                             'timestep', 'input_psnr_db', 'output_psnr_db'))
            for name in args.runs:
                sweep_run(args, Path(f'{args.run_prefix}_{name}'), name, FINAL_STEPS[RUNS.index(name)], writer)
            file.flush()
            temporary.replace(args.output)
        finally:
            if temporary.exists():
                temporary.unlink()


if __name__ == '__main__':
    main()
