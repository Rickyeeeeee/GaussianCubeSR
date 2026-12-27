import argparse
import hashlib
import json
import math
import os
import random
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from image_loss import load_image, read_colmap_views
from render import render_camera


def rgb_bytes(image):
    return (image.clamp(0, 1) * 255).round().byte()


def save_rgb(image, path):
    Image.fromarray(rgb_bytes(image).permute(1, 2, 0).cpu().numpy()).save(path)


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


def read_scene_list(path):
    scenes = sorted(line.strip() for line in path.read_text().splitlines() if line.strip())
    if not scenes or len(set(scenes)) != len(scenes):
        raise ValueError(f'Expected a nonempty list of unique scenes: {path}')
    return scenes


def reference_images(image_root, scenes, rng, count=None):
    if count is not None:
        scenes = rng.sample(scenes, min(count, len(scenes)))
        per_scene, extra = divmod(count, len(scenes))
    images = []
    for index, scene in enumerate(scenes):
        scene_dir = image_root / scene
        views = sorted(read_colmap_views(scene_dir), key=lambda camera: camera[0])
        if len({camera[0] for camera in views}) != len(views):
            raise ValueError(f'Duplicate camera image in {scene_dir}')
        if count is not None:
            num_views = per_scene + (index < extra)
            if num_views > len(views):
                raise ValueError(f'Need {num_views} distinct views in {scene_dir}, found {len(views)}')
            views = sorted(rng.sample(views, num_views), key=lambda camera: camera[0])
        for path, _, _, width, height in views:
            if not path.is_file():
                raise FileNotFoundError(path)
            images.append([scene, str(path.relative_to(scene_dir)), width, height])
    return images


def build_manifest(args, config, step):
    train_list = args.train_list.resolve()
    test_list = (args.test_list or args.checkpoint.with_name('test.txt')).resolve()
    image_root = (args.image_root or Path(config['image_loss']['image_root'])).resolve()
    train_scenes, test_scenes = read_scene_list(train_list), read_scene_list(test_list)
    if set(train_scenes).intersection(test_scenes):
        raise ValueError('Training and test reference lists must be disjoint')

    test = reference_images(image_root, test_scenes, random.Random(args.seed))
    by_view = {}
    for index, (_, image, _, _) in enumerate(test):
        by_view.setdefault(image, []).append(index)
    view_ids = sorted(by_view)
    if len(test) < 2 or any(len(indices) != len(test_scenes) for indices in by_view.values()):
        raise ValueError('Expected at least two test images and common view names across test scenes')
    if args.views_per_sample > len(view_ids):
        raise ValueError(f'Only {len(view_ids)} distinct test views are available per scene')

    rng = random.Random(args.seed)
    rng.shuffle(view_ids)
    schedule = [rng.choice(by_view[view_ids[i % len(view_ids)]])
                for i in range(args.num_samples * args.views_per_sample)]
    train = reference_images(image_root, train_scenes, random.Random(args.seed), args.train_images)
    sizes = {(width, height) for _, _, width, height in train + test}
    if len(sizes) != 1:
        raise ValueError(f'Expected one native resolution across references, found {sorted(sizes)}')
    return dict(checkpoint=str(args.checkpoint.resolve()), step=step, image_root=str(image_root),
                train_list=str(train_list), test_list=str(test_list), seed=args.seed, weights='ema',
                temperature=1.0, num_samples=args.num_samples, views_per_sample=args.views_per_sample,
                sampling_steps=args.sampling_steps, bound=config['data']['bound'],
                references=dict(train=train, test=test), camera_schedule=schedule)


@torch.no_grad()
def render_generated(output, manifest, device, rank, world_size):
    from tqdm import tqdm

    image_root = Path(manifest['image_root'])
    views_per_sample = manifest['views_per_sample']
    indices = range(rank, manifest['num_samples'], world_size)
    cameras = {}
    for index in tqdm(indices, desc='Rendering generated cubes', disable=rank != 0):
        volume = torch.load(output / 'volume_act' / f'sample_{index:06d}.pt', map_location=device, weights_only=True)
        for view_index in range(views_per_sample):
            camera_index = manifest['camera_schedule'][index * views_per_sample + view_index]
            scene, image, width, height = manifest['references']['test'][camera_index]
            if scene not in cameras:
                scene_dir = image_root / scene
                cameras[scene] = {str(path.relative_to(scene_dir)): (view, K)
                                  for path, view, K, _, _ in read_colmap_views(scene_dir)}
            view, K = cameras[scene][image]
            rgb = render_camera(volume, manifest['bound'], view.to(device), K.to(device), width, height)
            save_rgb(rgb, output / 'render_images' / f'sample_{index:06d}_view_{view_index:03d}.png')


class ReferenceImages(Dataset):
    def __init__(self, image_root, images):
        self.image_root = image_root
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        scene, image, width, height = self.images[index]
        return rgb_bytes(load_image(self.image_root / scene / image, width, height))


def score_renders(output, batch_size, cuda):
    from torch_fidelity import calculate_metrics

    manifest = json.loads((output / 'manifest.json').read_text())
    num_samples, views = manifest['num_samples'], manifest['views_per_sample']
    num_images = num_samples * views
    expected = {f'sample_{index:06d}_view_{view:03d}.png' for index in range(num_samples) for view in range(views)}
    render_dir = output / 'render_images'
    actual = {path.name for path in render_dir.glob('*.png') if path.is_file()}
    if actual != expected or len(manifest['camera_schedule']) != num_images or num_images < 2:
        raise ValueError(f'Expected a complete set of {num_images} manifest renders in {render_dir}, found {len(actual)}')

    metrics = {key: manifest[key] for key in ('checkpoint', 'step', 'weights', 'seed', 'temperature',
                                             'sampling_steps', 'num_samples', 'views_per_sample')}
    metrics.update(generated_images=num_images, feature_extractor='inception-v3-compat',
                   feature_layer=2048, torch_fidelity_version=version('torch-fidelity'), kid_subsets=100)
    image_root = Path(manifest['image_root'])
    with TemporaryDirectory(dir=output) as cache:
        for split in ('train', 'test'):
            ref = ReferenceImages(image_root, manifest['references'][split])
            subset_size = min(1000, num_images, len(ref))
            if subset_size < 2:
                raise ValueError(f'Expected at least two {split} reference images')
            scores = calculate_metrics(input1=str(render_dir), input2=ref, fid=True, kid=True,
                                       feature_layer_fid='2048', feature_layer_kid='2048', batch_size=batch_size,
                                       samples_find_ext='png', samples_shuffle=False, cuda=cuda, cache_root=cache,
                                       input1_cache_name='generated', kid_subsets=100, kid_subset_size=subset_size,
                                       rng_seed=manifest['seed'] % 2**32)
            fid = float(scores['frechet_inception_distance'])
            kid_mean = float(scores['kernel_inception_distance_mean'])
            kid_std = float(scores['kernel_inception_distance_std'])
            if not all(map(math.isfinite, (fid, kid_mean, kid_std))):
                raise ValueError(f'Nonfinite {split} FID or KID')
            metrics[split] = dict(reference_images=len(ref), reference_chairs=len({entry[0] for entry in ref.images}),
                                  fid=fid, kid_mean=kid_mean, kid_std=kid_std, kid_mean_per_mille=1000 * kid_mean,
                                  kid_std_per_mille=1000 * kid_std, kid_subset_size=subset_size)
        temporary = Path(cache) / 'metrics.json'
        temporary.write_text(json.dumps(metrics, indent=2) + '\n')
        temporary.replace(output / 'metrics.json')
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Sample a GaussianCube checkpoint and evaluate rendered FID and KID')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-list', type=Path)
    parser.add_argument('--test-list', type=Path)
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--num-samples', type=int, default=10000)
    parser.add_argument('--views-per-sample', type=int, default=5)
    parser.add_argument('--sampling-steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-images', type=int, default=50000, help='Size of the training reference')
    parser.add_argument('--metric-batch-size', type=int, default=32)
    parser.add_argument('--score-only', action='store_true', help='Score the existing manifest and renders')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.metric_batch_size < 1:
        parser.error('--metric-batch-size must be positive')
    if args.score_only:
        if int(os.environ.get('RANK', '0')) == 0:
            score_renders(output, args.metric_batch_size, torch.cuda.is_available())
        return
    if args.checkpoint is None or args.train_list is None:
        parser.error('--checkpoint and --train-list are required for generation')
    if (args.num_samples < 1 or args.views_per_sample < 1 or args.num_samples * args.views_per_sample < 2
            or args.train_images < 2 or args.sampling_steps < 3 or not 0 <= args.seed <= 2**64 - args.num_samples):
        parser.error('Require valid sample and view counts, at least two generated and training images, and a valid seed')
    if not torch.cuda.is_available():
        parser.error('CUDA is required to generate and render cubes')
    version('torch-fidelity')

    from common import barrier, setup_distributed
    from inference import generate

    distributed = setup_distributed('cuda')
    device, rank, world_size = distributed
    if rank == 0:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Output directory must be empty: {output}')
        print('Preparing training and test reference lists', flush=True)
        checkpoint = torch.load(str(args.checkpoint), map_location='cpu', weights_only=True, mmap=True)
        manifest = build_manifest(args, checkpoint['config'], int(checkpoint['step']))
        del checkpoint
        read_colmap_views.cache_clear()
        output.mkdir(parents=True, exist_ok=True)
        (output / 'render_images').mkdir()
        (output / 'manifest.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
    barrier()
    generation = argparse.Namespace(checkpoint=args.checkpoint, output_dir=output, num_samples=args.num_samples,
                                    sampling_steps=args.sampling_steps, seed=args.seed, temperature=1.0,
                                    device='cuda', raw_model=False, export_ply=False, render=False, render_video=False)
    generate(generation, distributed)
    manifest = json.loads((output / 'manifest.json').read_text())
    render_generated(output, manifest, device, rank, world_size)
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
    if rank == 0:
        score_renders(output, args.metric_batch_size, cuda=True)


if __name__ == '__main__':
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
