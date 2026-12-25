from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


def load_stats(root, grid_size):
    root = Path(root)
    mean = torch.load(root / 'mean_volume_act.pt', map_location='cpu', weights_only=True)
    std = torch.load(root / 'std_volume_act.pt', map_location='cpu', weights_only=True)
    expected = (grid_size, grid_size, grid_size, 14)
    if mean.shape != expected or std.shape != expected:
        raise ValueError(f'Expected statistics of shape {expected}')
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError('Invalid normalization statistics')
    return mean, std


def normalize(volume, mean, std, clip_input):
    volume = (volume.float() - mean) / std
    volume = volume.permute(3, 0, 1, 2).contiguous()
    if clip_input:
        # Match the original per-channel dynamic clipping.
        limits = torch.quantile(volume.abs().flatten(1), 0.995, dim=1).reshape(-1, 1, 1, 1)
        volume = torch.clamp(volume, -limits, limits)
    return volume


class VolumeDataset(Dataset):
    def __init__(self, root, grid_size, clip_input=True, split='train', return_index=False, max_samples=-1):
        self.root = Path(root)
        self.shape = (grid_size, grid_size, grid_size, 14)
        self.clip_input = clip_input
        self.return_index = return_index
        self.ids = [line.strip() for line in (self.root / f'{split}.txt').read_text().splitlines() if line.strip()]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError(f'{split} split must have unique, nonempty scene IDs')
        if max_samples != -1:
            if not 1 <= max_samples <= len(self.ids):
                raise ValueError(f'Expected between 1 and {len(self.ids)} samples from {split}, or -1 for all')
            self.ids = self.ids[:max_samples]
        self.paths = [self.root / 'volume_act' / (scene + '.pt') for scene in self.ids]
        for path in self.paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.mean, self.std = load_stats(root, grid_size)
        self.mean_float = self.mean.float()
        self.safe_std = torch.where(self.std.float() > 0, self.std.float(), 1.0)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        volume = torch.load(path, map_location='cpu', weights_only=True)
        if volume.shape != self.shape or not torch.isfinite(volume).all():
            raise ValueError(f'Invalid volume: {path}')
        volume = normalize(volume, self.mean_float, self.safe_std, self.clip_input)
        if not torch.isfinite(volume).all():
            raise ValueError(f'Nonfinite normalized volume: {path}')
        return (volume, index) if self.return_index else volume


def cache_volumes(dataset, device, batch_size, num_workers):
    # Use the existing CPU normalization and clipping once, in dataset order.
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == 'cuda',
                        generator=torch.Generator().manual_seed(0))
    cache = torch.empty((len(dataset), 14, *dataset.shape[:3]), dtype=torch.float32, device=device)
    offset = 0
    for batch in loader:
        volumes = batch[0] if dataset.return_index else batch
        cache[offset:offset + len(volumes)].copy_(volumes, non_blocking=device.type == 'cuda')
        offset += len(volumes)
    return cache
