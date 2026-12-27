import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch_fidelity import calculate_metrics, registry
from torch_fidelity.feature_extractor_base import FeatureExtractorBase

from evaluation import build_manifest, render_generated, score_renders


class RGBFeatures(FeatureExtractorBase):
    def __init__(self, name, features_list, **kwargs):
        super().__init__(name, features_list)

    @staticmethod
    def get_provided_features_list():
        return ('2048',)

    def forward(self, images):
        return (images.float().mean(dim=(2, 3)),)


class GenerationEvaluationTests(unittest.TestCase):
    def test_reference_selection_and_shared_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_list, train_list = root / 'test.txt', root / 'train.txt'
            train_list.write_text('train/b\ntrain/a\n')
            test_list.write_text('test/b\ntest/a\n')
            for index, scene in enumerate(('train/a', 'train/b', 'test/a', 'test/b')):
                scene_dir = root / scene
                sparse = scene_dir / 'sparse' / '0'
                sparse.mkdir(parents=True)
                (scene_dir / 'images').mkdir()
                (sparse / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 2 2 10 1 1\n')
                (sparse / 'images.txt').write_text(''.join(
                    f'{view} 1 0 0 0 {view} 0 3 1 {view:03d}.png\n\n' for view in range(3)
                ))
                for view in range(3):
                    color = (index * 60, view * 90, view * index * 20, 128)
                    Image.new('RGBA', (2, 2), color).save(scene_dir / 'images' / f'{view:03d}.png')

            args = Namespace(checkpoint=root / 'checkpoint_000010.pt', train_list=train_list, test_list=None,
                             image_root=None, num_samples=2, views_per_sample=2, sampling_steps=3,
                             seed=42, train_images=5)
            config = dict(image_loss=dict(image_root=str(root)), data=dict(bound=0.5))
            manifest = build_manifest(args, config, 10)
            self.assertEqual(manifest, build_manifest(args, config, 10))
            train = manifest['references']['train']
            test = manifest['references']['test']
            self.assertEqual(len({tuple(row) for row in train}), 5)
            self.assertEqual(sorted(sum(row[0] == scene for row in train) for scene in ('train/a', 'train/b')), [2, 3])
            self.assertEqual(len(test), 6)
            schedule = [test[i][1] for i in manifest['camera_schedule']]
            self.assertEqual(len(schedule), 4)
            self.assertTrue(all(len(set(schedule[i:i + 2])) == 2 for i in (0, 2)))

            output = root / 'output'
            (output / 'volume_act').mkdir(parents=True)
            (output / 'render_images').mkdir()
            (output / 'manifest.json').write_text(json.dumps(manifest))
            for index in range(2):
                torch.save(torch.full((2, 2, 2, 14), float(index)), output / 'volume_act' / f'sample_{index:06d}.pt')

            def render(volume, bound, view, K, width, height):
                rgb = torch.stack((volume.mean(), view[0, 3] / 3, view[0, 3] * volume.mean() / 3))
                return rgb[:, None, None].expand(3, height, width)

            with patch('evaluation.render_camera', side_effect=render):
                render_generated(output, manifest, torch.device('cpu'), rank=1, world_size=2)
                with self.assertRaisesRegex(ValueError, 'Expected a complete set of 4'):
                    score_renders(output, batch_size=2, cuda=False)
                render_generated(output, manifest, torch.device('cpu'), rank=0, world_size=2)

            calculate_cpu_metrics = partial(calculate_metrics, save_cpu_ram=True, verbose=False)
            with patch.dict(registry.FEATURE_EXTRACTORS_REGISTRY, {'inception-v3-compat': RGBFeatures}):
                with patch('torch_fidelity.calculate_metrics', calculate_cpu_metrics), redirect_stdout(StringIO()):
                    score_renders(output, batch_size=2, cuda=False)
            metrics = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(metrics['generated_images'], 4)
            self.assertEqual(metrics['train']['reference_images'], 5)
            self.assertEqual(metrics['test']['reference_images'], 6)
            self.assertNotEqual(metrics['train']['fid'], metrics['test']['fid'])
            self.assertEqual(metrics['test']['kid_subset_size'], 4)

            train_list.write_text('test/a\n')
            with self.assertRaisesRegex(ValueError, 'must be disjoint'):
                build_manifest(args, config, 10)
