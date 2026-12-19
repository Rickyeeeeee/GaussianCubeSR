import argparse
import copy
import hashlib
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from common import barrier, create_diffusion, load_config, save_checkpoint, setup_distributed
from dataset import VolumeDataset
from inference import generate_samples
from model.unet import UNetModel
from model.nn import update_ema


def parse_args():
    parser = argparse.ArgumentParser(description='Train an unconditional GaussianCube diffusion model')
    parser.add_argument('--config', default='configs/shapenet_uncond.yaml')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--bound', type=float)
    for name in ('batch-size', 'grad-accumulation', 'num-workers', 'max-steps', 'log-interval', 'save-interval', 'seed'):
        parser.add_argument('--' + name, type=int)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'))
    parser.add_argument('--sample-count', type=int, default=10, help='Generated cubes per checkpoint (0 disables sampling)')
    parser.add_argument('--sample-steps', type=int, default=300)
    parser.add_argument('--sample-seed', type=int, default=42)
    parser.add_argument('--sample-render', action='store_true')
    parser.add_argument('--sample-views', type=int, default=4)
    return parser.parse_args()


def train(args):
    config = load_config(args.config)
    settings = config['training']
    for key in settings:
        if getattr(args, key, None) is not None:
            settings[key] = getattr(args, key)
    if args.data_root is not None:
        config['data']['root'] = str(args.data_root.resolve())
    if args.bound is not None:
        config['data']['bound'] = args.bound
    bound = config['data']['bound']
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError('bound must be positive and finite')
    for key in ('batch_size', 'grad_accumulation', 'max_steps', 'log_interval', 'save_interval'):
        if settings[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if settings['num_workers'] < 0 or settings['warmup_steps'] < 0:
        raise ValueError('num_workers and warmup_steps must be nonnegative')
    precision = settings['precision']
    if precision not in ('fp32', 'fp16', 'bf16') or (args.device == 'cpu' and precision != 'fp32'):
        raise ValueError('CPU training requires fp32; CUDA supports fp32, fp16, and bf16')
    if args.sample_count < 0 or args.sample_steps < 3 or args.sample_views < 1:
        raise ValueError('Invalid checkpoint sampling settings')
    if args.sample_render and args.device != 'cuda':
        raise ValueError('Checkpoint rendering requires CUDA')
    config['sampling'] = dict(num_samples=args.sample_count, sampling_steps=args.sample_steps, seed=args.sample_seed,
                              render=args.sample_render, views=args.sample_views)
    device, rank, world_size = setup_distributed(args.device)
    seed = settings['seed']
    torch.manual_seed(seed)
    dataset = VolumeDataset(config['data']['root'], config['model']['image_size'], config['data']['clip_input'])
    split_hash = hashlib.sha256('\n'.join(dataset.ids).encode()).hexdigest()
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=settings['batch_size'], sampler=sampler, num_workers=settings['num_workers'],
                        pin_memory=device.type == 'cuda', drop_last=True, generator=torch.Generator().manual_seed(seed + rank))
    if len(loader) == 0:
        raise ValueError('Dataset is too small for the per-GPU batch size and world size')

    model = UNetModel(**config['model']).to(device)
    diffusion = create_diffusion(config['diffusion'])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    warmup = settings['warmup_steps']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / max(warmup, 1), 1.0))
    scaler = torch.cuda.amp.GradScaler(enabled=precision == 'fp16')
    step, epoch, batch_index, samples = 0, 0, 0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        previous = checkpoint['config']
        for key in ('model', 'diffusion', 'data'):
            if previous[key] != config[key]:
                raise ValueError(f'Resume {key} configuration does not match')
        for key in settings:
            if key not in ('max_steps', 'log_interval', 'save_interval', 'num_workers') and settings[key] != previous['training'][key]:
                raise ValueError(f'Resume training setting differs: {key}')
        if checkpoint['world_size'] != world_size or checkpoint['split_hash'] != split_hash:
            raise ValueError('Resume requires the same world size and training split')
        if not torch.equal(checkpoint['mean'], dataset.mean) or not torch.equal(checkpoint['std'], dataset.std):
            raise ValueError('Resume normalization statistics do not match')
        model.load_state_dict(checkpoint['model'])
        ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        step, epoch, batch_index, samples = (checkpoint[key] for key in ('step', 'epoch', 'batch_index', 'samples'))
        rng = checkpoint['rng'][rank]
        del checkpoint
    if world_size > 1:
        ddp_model = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None, broadcast_buffers=False)
    else:
        ddp_model = model
    torch.manual_seed(seed + rank)
    if args.resume:
        torch.set_rng_state(rng['cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(rng['cuda'], device)

    output = args.output_dir
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        # if not args.resume and output.exists() and any(output.iterdir()):
        #     raise FileExistsError(f'Output directory is not empty: {output}')
        output.mkdir(parents=True, exist_ok=True)
        (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (output / 'train.txt').write_text('\n'.join(dataset.ids) + '\n')
        torch.save(dataset.mean, output / 'mean_volume_act.pt')
        torch.save(dataset.std, output / 'std_volume_act.pt')
        writer = SummaryWriter(str(output / 'tensorboard'), purge_step=step + 1 if args.resume else None)
        print(f'{len(dataset)} scenes, {sum(p.numel() for p in model.parameters()):,} parameters, world size {world_size}', flush=True)
    barrier()

    # Restore the data cursor using the deterministic epoch permutation.
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(batch_index):
        next(iterator)

    def next_batch():
        nonlocal iterator, epoch, batch_index
        if batch_index == len(loader):
            epoch += 1
            batch_index = 0
            sampler.set_epoch(epoch)
            iterator = iter(loader)
        batch = next(iterator)
        batch_index += 1
        return batch.to(device, non_blocking=True)

    def save():
        local_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}
        all_rng = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(all_rng, local_rng)
        else:
            all_rng[0] = local_rng
        checkpoint_path = output / f'checkpoint_{step:06d}.pt'
        if rank == 0:
            state = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), step=step, epoch=epoch,
                         batch_index=batch_index, samples=samples, config=config, mean=dataset.mean, std=dataset.std,
                         split_hash=split_hash, world_size=world_size, rng=all_rng)
            save_checkpoint(checkpoint_path, state)
            print(f'Saved checkpoint at step {step}', flush=True)
        barrier()
        if args.sample_count:
            optimizer.zero_grad(set_to_none=True)
            sample_args = argparse.Namespace(checkpoint=checkpoint_path, output_dir=output / f'samples_{step:06d}',
                                             num_samples=args.sample_count, sampling_steps=args.sample_steps,
                                             seed=args.sample_seed, temperature=1.0, device=args.device, raw_model=False,
                                             export_ply=True, render=args.sample_render, render_video=False,
                                             views=args.sample_views, resolution=512, camera_distance=1.8,
                                             fov=math.degrees(0.8575560450553894), elevation=30.0)

            # Reuse EMA weights and preserve training RNG state.
            with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []):
                generate_samples(sample_args, ema, config, dataset.mean, dataset.std, device, rank, world_size)

    # Use autocast only for the model, preserving FP32 diffusion loss calculations.
    def predict(x, t, **kwargs):
        with torch.autocast(device_type=device.type, dtype=torch.float16 if precision == 'fp16' else torch.bfloat16, enabled=precision != 'fp32'):
            return ddp_model(x, t, **kwargs)

    start_step = step
    last_save = step
    log_totals = torch.zeros(5, device=device)
    log_steps = 0
    log_time = time.monotonic()
    log_samples = samples
    model.train()
    while step < settings['max_steps']:
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=device)
        accumulation = settings['grad_accumulation']
        for micro in range(accumulation):
            batch = next_batch()
            t = torch.randint(diffusion.num_timesteps, (batch.shape[0],), device=device)
            sync = ddp_model.no_sync() if world_size > 1 and micro < accumulation - 1 else nullcontext()
            with sync:
                losses, _ = diffusion.training_losses(predict, batch, t)
                loss = losses['loss'].mean() / accumulation
                scaler.scale(loss).backward()
            totals += torch.stack([losses[key].detach().mean() for key in ('loss', 'mse', 'vb')]) / accumulation
            samples += batch.shape[0] * world_size
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['grad_clip'])
        if precision != 'fp16' and not torch.isfinite(grad_norm):
            raise FloatingPointError('Nonfinite gradient norm')
        previous_scale = scaler.get_scale()
        used_lr = optimizer.param_groups[0]['lr']
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            if rank == 0:
                print(f'AMP overflow at step {step}, new scale {scaler.get_scale():g}', flush=True)
            continue
        scheduler.step()
        with torch.no_grad():
            update_ema(ema.parameters(), model.parameters(), rate=settings['ema_decay'])
        step += 1
        log_totals += torch.cat((totals, grad_norm.detach().reshape(1), totals.new_tensor([used_lr])))
        log_steps += 1
        if step % settings['log_interval'] == 0 or step == settings['max_steps']:
            if world_size > 1:
                dist.all_reduce(log_totals)
            values = (log_totals / (log_steps * world_size)).tolist()
            if rank == 0:
                speed = (samples - log_samples) / max(time.monotonic() - log_time, 1e-9)
                metrics = dict(zip(('loss', 'mse', 'vb', 'grad_norm', 'lr'), values))
                metrics.update(samples=samples, samples_per_second=speed)
                for key, value in metrics.items():
                    writer.add_scalar(key, value, step)
                print(f'Step {step}: ' + ' '.join(f'{k}={v:.5g}' for k, v in metrics.items()), flush=True)
            log_totals.zero_()
            log_steps = 0
            log_time, log_samples = time.monotonic(), samples
        if step % settings['save_interval'] == 0:
            save()
            last_save = step
    if step > start_step and last_save != step:
        save()
    if rank == 0:
        writer.close()


if __name__ == '__main__':
    try:
        train(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
