import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image

from image_loss import load_image, read_colmap_views
from render import render_camera


def save_rgb(image, path):
    pixels = (image.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def evaluate(model, diffusion, loader, dataset, config, device, output, lpips):
    precision = config['training']['precision']
    image_settings = config['image_loss']
    bound = config['data']['bound']
    mean, std = dataset.mean.float().to(device), dataset.std.float().to(device)
    totals = torch.zeros(6, dtype=torch.float64, device=device)

    def predict(x, t, **kwargs):
        with torch.autocast(device_type=device.type, dtype=torch.float16 if precision == 'fp16' else torch.bfloat16, enabled=precision != 'fp32'):
            return model(x, t, **kwargs)

    for batch, indices in loader:
        batch = batch.to(device, non_blocking=True)
        scene_ids = [dataset.ids[index] for index in indices.tolist()]
        seeds = [int.from_bytes(hashlib.sha256(f'42:{scene}'.encode()).digest()[:8], 'little') for scene in scene_ids]
        timesteps, noise = [], []

        # Use a fixed seed per test scene, independent of rank and training randomness.
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(seed)
            timesteps.append(torch.randint(diffusion.num_timesteps, (), device=device, generator=generator))
            noise.append(torch.randn(batch.shape[1:], device=device, generator=generator))
        t = torch.stack(timesteps)
        losses, prediction = diffusion.training_losses(predict, batch, t, noise=torch.stack(noise))
        totals[:3] += torch.stack([losses[key].sum(dtype=torch.float64) for key in ('loss', 'mse', 'vb')])
        totals[5] += len(batch)
        denoised = prediction['model_output'].float().permute(0, 2, 3, 4, 1) * std + mean
        noisy = prediction['x_t'].float().permute(0, 2, 3, 4, 1) * std + mean

        for scene, seed, timestep, volume, noisy_volume in zip(scene_ids, seeds, t.tolist(), denoised, noisy):
            scene_dir = Path(image_settings['image_root']) / scene
            views = read_colmap_views(scene_dir)
            generator = torch.Generator().manual_seed(seed)
            camera_index = int(torch.randint(len(views), (), generator=generator))
            path, view, K, width, height = views[camera_index]
            view, K = view.to(device), K.to(device)
            rendered = render_camera(volume, bound, view, K, width, height)
            noisy_rendered = render_camera(noisy_volume, bound, view, K, width, height)
            target = load_image(path, width, height).to(device)
            if lpips is not None:
                totals[3] += F.l1_loss(rendered, target)
                totals[4] += lpips(rendered[None].clamp(0, 1), target[None])
                lpips.reset()

            volume_path = output / 'volume_act' / (scene + '.pt')
            volume_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(volume.contiguous().cpu(), volume_path)
            render_dir = output / 'render_images' / scene
            render_dir.mkdir(parents=True, exist_ok=True)
            save_rgb(noisy_rendered, render_dir / 'noisy.png')
            save_rgb(rendered, render_dir / 'prediction.png')
            save_rgb(target, render_dir / 'ground_truth.png')
            metadata = dict(scene=scene, timestep=timestep, noise_seed=seed,
                            sigma=float(diffusion.sqrt_one_minus_alphas_cumprod[timestep]),
                            camera=str(path.relative_to(scene_dir)))
            (render_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')

    if dist.is_initialized():
        dist.all_reduce(totals)
    if int(totals[5]) != len(dataset) or not torch.isfinite(totals).all():
        raise ValueError('Invalid test loss or incomplete test split evaluation')
    values = (totals[:5] / totals[5]).tolist()
    metrics = dict(zip(('diffusion_loss', 'mse', 'vb'), values[:3]))
    metrics['loss'] = metrics['diffusion_loss']
    if lpips is not None:
        metrics.update(image_l1=values[3], image_lpips=values[4])
        metrics['loss'] += image_settings['l1_weight'] * values[3] + image_settings['lpips_weight'] * values[4]
    return metrics
