import math
from pathlib import Path

import torch
import torch.nn.functional as F


def decode_volume(volume, bound):
    k = volume.shape[0]
    if volume.shape != (k, k, k, 14) or not torch.isfinite(volume).all():
        raise ValueError('Expected a finite degree-zero GaussianCube')
    axis = torch.linspace(-bound, bound, k, device=volume.device, dtype=volume.dtype)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(-1, 3)
    values = volume.reshape(-1, 14)
    means = values[:, :3] + grid
    sh = values[:, None, 3:6].contiguous()
    opacity = values[:, 6].clamp(0, 1)
    scales = values[:, 7:10].clamp(0, 1)
    rotation = values[:, 10:14]
    rotation = torch.where(rotation.norm(dim=1, keepdim=True) < 1e-12, rotation.new_tensor([1, 0, 0, 0]), rotation)
    quats = F.normalize(rotation, dim=-1)
    return means.contiguous(), quats.contiguous(), scales.contiguous(), opacity.contiguous(), sh


def render_camera(volume, bound, view, K, width, height):
    return render_cameras(volume, bound, view[None], K[None], width, height)[0]


def render_cameras(volume, bound, views, intrinsics, width, height):
    from gsplat.rendering import rasterization

    means, quats, scales, opacity, sh = decode_volume(volume, bound)
    rgb, _, _ = rasterization(means, quats, scales, opacity, sh, views, intrinsics, width, height,
                              sh_degree=0, backgrounds=means.new_ones((len(views), 3)), packed=False)
    return rgb[..., :3].permute(0, 3, 1, 2)


def export_ply(volume, bound, path):
    means, quats, scales, opacity, sh = decode_volume(volume.cpu(), bound)
    # Standard Gaussian-splat PLY stores opacity logits and log scales.
    data = torch.cat((means, torch.zeros_like(means), sh[:, 0], torch.logit(opacity[:, None], eps=1e-6),
                      scales.clamp_min(1e-8).log(), quats), dim=1).numpy().astype('<f4')
    names = ('x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
             'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3')
    with open(path, 'wb') as handle:
        header = f'ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n'
        header += ''.join(f'property float {name}\n' for name in names) + 'end_header\n'
        handle.write(header.encode('ascii'))
        handle.write(data.tobytes())


def orbit_camera(azimuth, elevation, radius, fov, resolution, device):
    az, el = math.radians(azimuth), math.radians(elevation)
    position = torch.tensor([radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el)], device=device)
    forward = F.normalize(-position, dim=0)
    right = F.normalize(torch.linalg.cross(forward, position.new_tensor([0, 0, 1])), dim=0)
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack((right, down, forward))
    view = torch.eye(4, device=device)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ position
    focal = resolution / (2 * math.tan(math.radians(fov) / 2))
    K = position.new_tensor([[focal, 0, resolution / 2], [0, focal, resolution / 2], [0, 0, 1]])
    return view[None], K[None]


@torch.no_grad()
def render_turntable(volume, bound, output, sample_name, views, resolution, distance, fov, elevation, video):
    import imageio.v2 as imageio
    from gsplat.rendering import rasterization

    means, quats, scales, opacity, sh = decode_volume(volume, bound)
    output = Path(output)
    (output / 'render_images').mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(views):
        view, K = orbit_camera(360 * i / views, elevation, distance, fov, resolution, volume.device)
        rgb, _, _ = rasterization(means, quats, scales, opacity, sh, view, K, resolution, resolution,
                                  sh_degree=0, backgrounds=means.new_ones((1, 3)), packed=False)
        frame = (rgb[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy()
        imageio.imwrite(output / 'render_images' / f'{sample_name}_cam_{i:02d}.png', frame)
        if video:
            frames.append(frame)
    if video:
        (output / 'videos').mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(output / 'videos' / f'{sample_name}.mp4', frames, fps=30)
