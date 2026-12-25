import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from common import create_diffusion, load_config
from dataset import VolumeDataset, cache_volumes
from evaluation import evaluate
from image_loss import load_image, read_colmap_views
from model.unet import UNetModel
from model.dpmsolver import DPM_Solver, NoiseScheduleVP, model_wrapper
from render import decode_volume, export_ply, orbit_camera


class PipelineTests(unittest.TestCase):
    def test_dataset_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'volume_act' / 'chair').mkdir(parents=True)
            (root / 'train.txt').write_text('chair/a\n')
            mean = torch.ones(4, 4, 4, 14, dtype=torch.float64)
            std = torch.full_like(mean, 2)
            std[..., 0] = 0
            volume = mean + 2
            torch.save(mean, root / 'mean_volume_act.pt')
            torch.save(std, root / 'std_volume_act.pt')
            torch.save(volume, root / 'volume_act/chair/a.pt')
            dataset = VolumeDataset(root, 4, clip_input=False)
            x = dataset[0]
            self.assertEqual(x.shape, (14, 4, 4, 4))
            self.assertEqual(x.dtype, torch.float32)
            torch.testing.assert_close(x[0], torch.full_like(x[0], 2))
            torch.testing.assert_close(x[1:], torch.ones_like(x[1:]))
            indexed = VolumeDataset(root, 4, clip_input=False, return_index=True)
            torch.testing.assert_close(indexed[0][0], x)
            self.assertEqual(indexed[0][1], 0)

    def test_cached_volumes_and_distributed_order(self):
        from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'volume_act').mkdir()
            (root / 'train.txt').write_text('a\nb\nc\nd\ne\n')
            torch.save(torch.zeros(4, 4, 4, 14), root / 'mean_volume_act.pt')
            torch.save(torch.ones(4, 4, 4, 14), root / 'std_volume_act.pt')
            for scene in 'abcde':
                torch.save(torch.randn(4, 4, 4, 14), root / 'volume_act' / f'{scene}.pt')
            dataset = VolumeDataset(root, 4, return_index=True)
            limited = VolumeDataset(root, 4, return_index=True, max_samples=1)
            self.assertEqual(limited.ids, ['a'])
            torch.testing.assert_close(limited[0][0], dataset[0][0])
            torch.testing.assert_close(limited.mean, dataset.mean)
            torch.testing.assert_close(limited.std, dataset.std)
            with self.assertRaises(ValueError):
                VolumeDataset(root, 4, max_samples=6)
            cache = cache_volumes(dataset, torch.device('cpu'), batch_size=2, num_workers=0)
            for rank in range(2):
                sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=42, drop_last=True)
                for epoch in range(2):
                    sampler.set_epoch(epoch)
                    loader = DataLoader(dataset, batch_size=2, sampler=sampler, drop_last=True)
                    for (volume, indices), cached_indices in zip(loader, BatchSampler(sampler, 2, drop_last=True)):
                        torch.testing.assert_close(indices, torch.tensor(cached_indices))
                        torch.testing.assert_close(volume, cache[indices], rtol=0, atol=0)

    def test_denoising_evaluation(self):
        from torch.utils.data import DataLoader, Subset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'volume_act' / 'chair').mkdir(parents=True)
            scenes = ['chair/a', 'chair/b', 'chair/c']
            (root / 'test.txt').write_text('\n'.join(scenes) + '\n')
            torch.save(torch.zeros(4, 4, 4, 14), root / 'mean_volume_act.pt')
            torch.save(torch.ones(4, 4, 4, 14), root / 'std_volume_act.pt')
            for i, scene in enumerate(scenes, 1):
                torch.save(torch.full((4, 4, 4, 14), float(i)), root / 'volume_act' / (scene + '.pt'))
                image_dir = root / scene
                (image_dir / 'sparse/0').mkdir(parents=True)
                (image_dir / 'images').mkdir()
                (image_dir / 'sparse/0/cameras.txt').write_text('1 SIMPLE_PINHOLE 2 2 10 1 1\n')
                (image_dir / 'sparse/0/images.txt').write_text('1 1 0 0 0 0 0 3 1 000.png\n\n2 1 0 0 0 1 0 3 1 001.png\n\n')
                Image.new('RGB', (2, 2), (255, 255, 255)).save(image_dir / 'images/000.png')
                Image.new('RGB', (2, 2), (255, 255, 255)).save(image_dir / 'images/001.png')
            dataset = VolumeDataset(root, 4, split='test', return_index=True)
            config = load_config('configs/shapenet_uncond.yaml')
            config['training']['precision'] = 'fp32'
            config['image_loss']['image_root'] = str(root)
            diffusion = create_diffusion(config['diffusion'])

            def model(x, t):
                return torch.zeros_like(x).repeat(1, 2, 1, 1, 1)

            def render(volume, bound, view, K, width, height):
                return volume[..., 0].mean().expand(3, height, width)

            class LPIPS:
                def __call__(self, prediction, target):
                    return prediction.new_tensor(0.25)

                def reset(self):
                    pass

            with patch('evaluation.render_camera', side_effect=render):
                metrics = evaluate(model, diffusion, DataLoader(dataset, batch_size=2), dataset, config,
                                   torch.device('cpu'), root / 'first', None)
                with_images = evaluate(model, diffusion, DataLoader(Subset(dataset, [2, 0, 1]), batch_size=1), dataset, config,
                                       torch.device('cpu'), root / 'second', LPIPS())
            self.assertAlmostEqual(metrics['mse'], 14 / 3, places=5)
            self.assertNotIn('image_l1', metrics)
            self.assertAlmostEqual(with_images['diffusion_loss'], metrics['diffusion_loss'], places=5)
            self.assertAlmostEqual(with_images['image_l1'], 1.0)
            self.assertAlmostEqual(with_images['image_lpips'], 0.25)
            self.assertAlmostEqual(with_images['loss'], with_images['diffusion_loss'] + 12.5)
            for scene in scenes:
                path = Path('render_images') / scene
                for name in ('noisy.png', 'prediction.png', 'ground_truth.png', 'metadata.json'):
                    self.assertEqual((root / 'first' / path / name).read_bytes(),
                                     (root / 'second' / path / name).read_bytes())
                torch.testing.assert_close(torch.load(root / 'first' / 'volume_act' / (scene + '.pt'), weights_only=True),
                                           torch.zeros(4, 4, 4, 14))

    def test_image_camera_and_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sparse = root / 'sparse' / '0'
            sparse.mkdir(parents=True)
            (root / 'images').mkdir()
            (sparse / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 2 2 10 1 1\n')
            (sparse / 'images.txt').write_text('# cameras\n0 0 0 0 1 0 0 3 1 000.png\n\n1 1 0 0 0 1 2 3 1 001.png\n\n')
            path = root / 'images' / '000.png'
            Image.new('RGBA', (2, 2), (255, 0, 0, 128)).save(path)
            views = read_colmap_views(root)
            self.assertEqual(len(views), 2)
            name, view, K, width, height = views[0]
            self.assertEqual(name, path)
            torch.testing.assert_close(view, torch.diag(torch.tensor([-1., -1., 1., 1.])) + torch.tensor([
                [0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 3.], [0., 0., 0., 0.]]))
            torch.testing.assert_close(K, torch.tensor([[10., 0., 1.], [0., 10., 1.], [0., 0., 1.]]))
            image = load_image(name, width, height)
            torch.testing.assert_close(image[:, 0, 0], torch.tensor([1., 127/255, 127/255]))

    def test_decode_gradients(self):
        volume = torch.randn(4, 4, 4, 14)
        volume[..., 6:10] = 0.5
        volume[0, 0, 0, 10:] = 0
        volume.requires_grad_()
        decoded = decode_volume(volume, 0.5)
        sum(value.sum() for value in decoded).backward()
        self.assertTrue(torch.isfinite(volume.grad).all())
        self.assertTrue((volume.grad.abs().sum(dim=(0, 1, 2)) > 0).all())

    def test_model_loss_and_solver(self):
        config = load_config('configs/shapenet_uncond.yaml')
        config['model'].update(image_size=4, model_channels=32, num_res_blocks=1,
                               channel_mult='1,2', attention_resolutions='2', num_head_channels=32)
        model = UNetModel(**config['model'])
        diffusion = create_diffusion(config['diffusion'])
        x = torch.randn(1, 14, 4, 4, 4)
        t = torch.tensor([500])
        self.assertEqual(model(x, t).shape, (1, 28, 4, 4, 4))
        losses, _ = diffusion.training_losses(model, x, t)
        losses['loss'].mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(torch.isfinite(losses['vb']).all())
        schedule = NoiseScheduleVP(betas=torch.from_numpy(diffusion.betas))
        solver = DPM_Solver(model_wrapper(model.eval(), schedule, model_type='x_start'), schedule, algorithm_type='dpmsolver++')
        sample = solver.sample(x, steps=4, t_start=1.0, t_end=0.001, order=3)
        self.assertEqual(sample.shape, x.shape)
        self.assertTrue(torch.isfinite(sample).all())

    def test_decode_and_export(self):
        for k in (16, 32):
            volume = torch.zeros(k, k, k, 14)
            volume[..., 6] = 0.5
            volume[..., 7:10] = 0.01
            xyz, quat, scales, opacity, sh = decode_volume(volume, 0.5)
            self.assertEqual(xyz.shape, (k ** 3, 3))
            torch.testing.assert_close(xyz[0], torch.full((3,), -0.5))
            torch.testing.assert_close(xyz[-1], torch.full((3,), 0.5))
            torch.testing.assert_close(quat[:, 0], torch.ones(k ** 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.ply'
            export_ply(volume, 0.5, path)
            header, data = path.read_bytes().split(b'end_header\n', 1)
            self.assertIn(b'element vertex 32768', header)
            self.assertEqual(len(data), 32768 * 17 * 4)
        view, K = orbit_camera(0, 30, 1.8, 49, 512, torch.device('cpu'))
        torch.testing.assert_close(view[0, :3, 3], torch.tensor([0., 0., 1.8]), atol=1e-6, rtol=1e-6)
        self.assertEqual(K[0, 0, 2], 256)


if __name__ == '__main__':
    unittest.main()
