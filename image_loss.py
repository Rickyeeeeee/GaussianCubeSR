from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from render import render_camera


@lru_cache(maxsize=1024)
def read_colmap_views(scene_dir):
    sparse = scene_dir / 'sparse' / '0'
    cameras = {}
    for line in (sparse / 'cameras.txt').read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        camera_id, model, width, height = fields[:4]
        params = list(map(float, fields[4:]))
        if model == 'SIMPLE_PINHOLE':
            fx, cx, cy = params
            fy = fx
        elif model == 'PINHOLE':
            fx, fy, cx, cy = params
        else:
            raise ValueError(f'Unsupported camera model {model}: {scene_dir}')
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
        cameras[int(camera_id)] = (K, int(width), int(height))

    # COLMAP stores a world-to-camera quaternion and translation followed by a points line.
    views = []
    lines = iter(line for line in (sparse / 'images.txt').read_text().splitlines() if not line.lstrip().startswith('#'))
    for line in lines:
        if not line.strip():
            continue
        fields = line.split(maxsplit=9)
        next(lines, None)
        w, x, y, z = F.normalize(torch.tensor(list(map(float, fields[1:5])), dtype=torch.float32), dim=0)
        view = torch.eye(4)
        view[:3, :3] = torch.tensor([
            [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
            [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
            [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
        ])
        view[:3, 3] = torch.tensor(list(map(float, fields[5:8])))
        K, width, height = cameras[int(fields[8])]
        views.append((scene_dir / 'images' / fields[9], view, K, width, height))
    if not views:
        raise ValueError(f'No COLMAP views found: {scene_dir}')
    return views


def load_image(path, width, height):
    with Image.open(path) as image:
        rgba = torch.from_numpy(np.array(image.convert('RGBA'))).float() / 255
    if rgba.shape[:2] != (height, width):
        raise ValueError(f'Image dimensions do not match camera: {path}')
    alpha = rgba[..., 3:4]
    return (rgba[..., :3] * alpha + (1 - alpha)).permute(2, 0, 1).contiguous()


def create_lpips(device):
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    return LearnedPerceptualImagePatchSimilarity(net_type='vgg', normalize=True).to(device).eval().requires_grad_(False)


def image_losses(prediction, indices, scene_ids, settings, mean, std, bound, lpips):
    selected = torch.randperm(len(indices))[:settings['scenes_per_microbatch']]
    volumes = prediction[selected.to(prediction.device)].float().permute(0, 2, 3, 4, 1) * std + mean
    rendered, targets = [], []
    for volume, index in zip(volumes, indices[selected].tolist()):
        scene_dir = Path(settings['image_root']) / scene_ids[index]
        views = read_colmap_views(scene_dir)
        path, view, K, width, height = views[int(torch.randint(len(views), ()))]
        rendered.append(render_camera(volume, bound, view.to(volume.device), K.to(volume.device), width, height))
        targets.append(load_image(path, width, height).to(volume.device))
    rendered, targets = torch.stack(rendered), torch.stack(targets)
    l1 = F.l1_loss(rendered, targets)

    # LPIPS expects RGB values in [0, 1]; the L1 loss also penalizes out-of-range predictions.
    perceptual = lpips(rendered.clamp(0, 1), targets)
    lpips.reset()
    return l1, perceptual
