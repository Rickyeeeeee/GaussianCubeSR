import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = ('1', '10', '100', '1000', 'all')
FINAL_STEPS = (10000, 10000, 40000, 100000, 200000)
PREFIX = '/project2/ricky/outputs/gaussiancube/shapenet_128_generalization'
OUTPUT = Path('output/generalization_figures')
COLORS = ('#482878', '#3e5eaa', '#167d8d', '#49813b', '#bf5b22')
SAMPLE_IDS = (0, 1, 2, 3)
MILESTONES = (5000, 25000, 50000, 100000, 150000, 200000)


def save_figure(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(rows)


def read_scalars(run, final_step):
    for path in sorted((run / 'tensorboard').glob('events.*'), reverse=True):
        event = EventAccumulator(str(path), size_guidance={'scalars': 0}).Reload()
        tags = set(event.Tags()['scalars'])
        needed = {'loss', 'diffusion_loss', 'test/loss', 'test/diffusion_loss'}
        if not needed.issubset(tags):
            continue
        train, test = event.Scalars('diffusion_loss'), event.Scalars('test/diffusion_loss')
        if train[0].step > 100 or test[0].step > 1000 or min(train[-1].step, test[-1].step) < final_step:
            continue
        series = {}
        for tag in sorted(tags):
            values = {}
            for item in event.Scalars(tag):
                if item.step <= final_step:
                    values[item.step] = item.value
            series[tag] = sorted(values.items())
        return path, series
    raise ValueError(f'No complete TensorBoard event stream through step {final_step}: {run}')


def trace(ax, series, tag, label, color, marker=None):
    steps, values = zip(*series[tag])
    ax.plot(np.asarray(steps) / 1000, values, color=color, label=label, linewidth=1.3,
            marker=marker, markersize=2)


def loss_figures(runs, counts, configs, output):
    records = [read_scalars(run, step) for run, step in zip(runs, FINAL_STEPS)]
    rows = [('run', 'training_chairs', 'tag', 'step', 'value', 'event_file')]
    for name, count, (source, series) in zip(RUNS, counts, records):
        rows.extend((name, count, tag, step, value, str(source))
                    for tag, items in series.items() for step, value in items)
    write_csv(output / 'loss_curves.csv', rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), layout='constrained')
    series = records[-1][1]
    activation = configs[-1]['image_loss']['start_step'] / 1000
    for ax, title, tag in zip(axes, ('Diffusion loss', 'Total objective'), ('diffusion_loss', 'loss')):
        trace(ax, series, tag, 'Training', '#286293')
        trace(ax, series, 'test/' + tag, 'Held-out test', '#c65b28', '.')
        ax.axvline(activation, color='#64748b', linestyle='--', linewidth=1, label='Render loss starts')
        ax.set(title=title, xlabel='Optimizer steps (thousands)', ylabel='Loss', yscale='log')
        ax.grid(alpha=.24)
        ax.legend(frameon=False)
    fig.suptitle(f'Full training run · {counts[-1]:,} chairs', fontweight='bold')
    save_figure(fig, output / 'full_loss')

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), layout='constrained')
    for ax, split, tag in zip(axes, ('Training', 'Held-out test'), ('diffusion_loss', 'test/diffusion_loss')):
        for (_, series), color, count, final, config in zip(records, COLORS, counts, FINAL_STEPS, configs):
            activation = config['image_loss']['start_step'] / 1000
            label = f'{count:,} chairs · {final // 1000}k final · render at {activation:g}k'
            trace(ax, series, tag, label, color, '.' if split == 'Held-out test' else None)
            ax.axvline(activation, color=color, linestyle=':', linewidth=.85, alpha=.65)
            if split == 'Training':
                x, y = series[tag][-1]
                ax.scatter(x / 1000, y, s=22, color=color, zorder=4)
        ax.set(title=split, xlabel='Optimizer steps (thousands)', ylabel='Diffusion loss', yscale='log')
        ax.grid(alpha=.24)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Diffusion loss across training-set sizes', fontweight='bold')
    save_figure(fig, output / 'compare_loss')


def contact_sheet(title, subtitle, columns, rows, tile=152, step=None):
    width, label_width, top = 1600, 255, 130
    row_height = tile + 12
    img = Image.new('RGB', (width, top + row_height * len(rows) + 18), '#f1f4f8')
    draw = ImageDraw.Draw(img)
    bold = 'DejaVuSans-Bold.ttf'
    regular = 'DejaVuSans.ttf'
    draw.text((28, 14), title, font=ImageFont.truetype(bold, 34), fill='#15263b')
    draw.text((29, 61), subtitle, font=ImageFont.truetype(regular, 21), fill='#43566d')
    if step is not None:
        draw.rounded_rectangle((1230, 10, 1582, 106), radius=14, fill='#15263b')
        draw.text((1406, 22), 'ITERATION', anchor='mt', font=ImageFont.truetype(bold, 17), fill='#c7d9ec')
        draw.text((1406, 44), f'{step:,}', anchor='mt', font=ImageFont.truetype(bold, 53), fill='#ffffff')
    cell_width = (width - label_width - 22) // len(columns)
    for col, label in enumerate(columns):
        center = label_width + cell_width * col + cell_width // 2
        draw.text((center, top - 12), label, anchor='ms', font=ImageFont.truetype(bold, 17), fill='#263a52')
    for row, (label, paths) in enumerate(rows):
        y = top + row * row_height
        draw.rounded_rectangle((18, y + 1, width - 18, y + tile + 5), radius=12, fill='#ffffff')
        draw.multiline_text((30, y + tile // 2 - (24 if '\n' in label else 12)),
                            label, font=ImageFont.truetype(bold, 18), fill='#263a52', spacing=8)
        for col, path in enumerate(paths):
            with Image.open(path) as source:
                frame = source.convert('RGB')
                frame.thumbnail((min(tile, cell_width - 10), tile), Image.Resampling.LANCZOS)
            x = label_width + cell_width * col + (cell_width - frame.width) // 2
            img.paste(frame, (x, y + (tile - frame.height) // 2 + 3))
    return img


def animate(path, frames, fps):
    with TemporaryDirectory(dir=path.parent) as temp:
        temp = Path(temp)
        for index, frame in enumerate(frames):
            frame.save(temp / f'{index:04d}.png', compress_level=1)
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-framerate', str(fps),
               '-i', str(temp / '%04d.png'), '-filter_threads', '2']
        subprocess.run(cmd + ['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-threads', '2',
                              '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path.with_suffix('.mp4'))],
                       check=True)
        subprocess.run(cmd + ['-filter_complex_threads', '2', '-filter_complex',
                              'scale=880:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
                              '-loop', '0', str(path.with_suffix('.gif'))], check=True)


def generation_images(run, step):
    directory = run / f'samples_{step:06d}' / 'render_images'
    return [directory / f'sample_{index:06d}_cam_00.png' for index in SAMPLE_IDS]


def test_images(run, step, scene):
    directory = run / f'test_{step:06d}' / 'render_images' / scene
    return [directory / name for name in ('noisy.png', 'prediction.png', 'ground_truth.png')]


def saved_psnr(noisy_path, target_path):
    with Image.open(noisy_path) as noisy, Image.open(target_path) as target:
        mse = np.mean(((np.asarray(noisy, dtype=np.float32) - np.asarray(target, dtype=np.float32)) / 255) ** 2)
    return float(-10 * np.log10(max(mse, 1e-12)))


def media(runs, counts, output):
    full = runs[-1]
    sample_steps = [sorted(int(path.name[8:]) for path in run.glob('samples_*')
                           if path.name[8:].isdigit() and int(path.name[8:]) <= final)
                    for run, final in zip(runs, FINAL_STEPS)]
    if any(not steps or steps[-1] != final for steps, final in zip(sample_steps, FINAL_STEPS)):
        raise ValueError('A final-checkpoint generation snapshot is missing')
    columns = [f'Seed {42 + i}' for i in SAMPLE_IDS]
    full_gen = 'Unconditional generation during training'
    subtitle = f'{counts[-1]:,} training chairs · Same seeds and camera at every step'
    contact_sheet(full_gen, subtitle, columns,
                  [(f'{s // 1000}k steps', generation_images(full, s)) for s in MILESTONES]
                  ).save(output / 'full_generation.png')
    animate(output / 'full_generation',
            (contact_sheet(full_gen, subtitle, columns, [('', generation_images(full, s))],
                           tile=285, step=s) for s in sample_steps[-1]), fps=4)

    compare_gen = 'Unconditional generation across training-set sizes'
    final_rows = [(f'{n:,} chairs\n{s // 1000}k steps', generation_images(run, s))
                  for run, n, s in zip(runs, counts, FINAL_STEPS)]
    contact_sheet(compare_gen, 'Final checkpoint of each run · Same seeds and camera',
                  columns, final_rows).save(output / 'compare_generation.png')

    def compare_frame(step):
        rows = []
        for run, count, available in zip(runs, counts, sample_steps):
            current = max(s for s in available if s <= step)
            status = ' · final' if step >= available[-1] else ''
            rows.append((f'{count:,} chairs\n{current // 1000}k steps{status}', generation_images(run, current)))
        return contact_sheet(compare_gen, 'Same seeds and camera · Finished runs hold their final frame',
                             columns, rows, tile=126, step=step)

    animate(output / 'compare_generation', (compare_frame(s) for s in sample_steps[-1]), fps=4)

    scenes = (full / 'test.txt').read_text().split()
    ranked = sorted((saved_psnr(test_images(full, 1000, scene)[0], test_images(full, 1000, scene)[2]), scene)
                    for scene in scenes)
    examples = [ranked[round(q * (len(ranked) - 1))] for q in (.15, .50, .85)]
    labels = [f'{severity} · {psnr:.1f} dB'
              for severity, (psnr, _) in zip(('Low', 'Medium', 'High'), examples)]
    fixed = {}
    for _, scene in examples:
        paths = test_images(full, 1000, scene)
        fixed[scene] = (paths[0].read_bytes(), paths[2].read_bytes(),
                        json.loads(paths[0].with_name('metadata.json').read_text()))

    def denoise_images(run, step, scene):
        paths = test_images(run, step, scene)
        observed = (paths[0].read_bytes(), paths[2].read_bytes(),
                    json.loads(paths[0].with_name('metadata.json').read_text()))
        if observed != fixed[scene]:
            raise ValueError(f'The held-out input, target or camera differs: {paths[0].parent}')
        return paths

    title = 'One-step denoising on held-out chairs'
    denoise_columns = ['Noisy input', 'One-step prediction', 'Original RGB']
    milestone_columns = ['Noisy input', *[f'{s // 1000}k steps' for s in MILESTONES], 'Original RGB']
    milestone_rows = []
    for label, (_, scene) in zip(labels, examples):
        noisy, _, target = denoise_images(full, MILESTONES[0], scene)
        predictions = [denoise_images(full, step, scene)[1] for step in MILESTONES]
        milestone_rows.append((label, [noisy, *predictions, target]))
    contact_sheet(title, 'Full training run · The same three chairs and cameras at every step',
                  milestone_columns, milestone_rows, tile=156).save(output / 'full_denoising.png')
    animate(output / 'full_denoising', (
        contact_sheet(title, 'Same held-out chairs · Row labels give input PSNR',
                      denoise_columns, [(label, denoise_images(full, s, scene))
                                        for label, (_, scene) in zip(labels, examples)], tile=192, step=s)
        for s in range(1000, FINAL_STEPS[-1] + 1, 1000)), fps=8)
    headers = ['Noisy input', *[f'{n:,} · {s // 1000}k' for n, s in zip(counts, FINAL_STEPS)], 'Original RGB']
    rows = []
    for label, (_, scene) in zip(labels, examples):
        noisy, _, target = denoise_images(full, FINAL_STEPS[-1], scene)
        predictions = [denoise_images(run, step, scene)[1] for run, step in zip(runs, FINAL_STEPS)]
        rows.append((label, [noisy, *predictions, target]))
    contact_sheet('One-step denoising across training-set sizes',
                  'Final checkpoints · Column labels give training chairs and optimizer steps', headers, rows,
                  tile=174).save(output / 'compare_denoising.png')
    write_csv(output / 'denoising_examples.csv',
              [('label', 'scene', 'input_psnr_db'), *[(label, scene, psnr)
                                                     for label, (psnr, scene) in zip(labels, examples)]])


def psnr_figure(source, output):
    groups = defaultdict(list)
    counts, training_counts, final_steps = {}, {}, {}
    with source.open(newline='') as file:
        for row in csv.DictReader(file):
            run, split, scene = row['run'], row['split'], row['scene']
            x, y = float(row['input_psnr_db']), float(row['output_psnr_db'])
            groups[run, split, int(x // 3), scene].append((x, y))
            counts.setdefault((run, split), set()).add(scene)
            training_counts[run], final_steps[run] = int(row['training_chairs']), int(row['step'])
    bins = defaultdict(list)
    for (run, split, bin_id, _), values in groups.items():
        bins[run, split, bin_id].append(np.mean(values, axis=0))
    rows = []
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11.2, 5.0), layout='constrained')
    endpoints = []
    for ax, split in zip(axes, ('train', 'test')):
        for run, color in zip(RUNS, COLORS):
            if (run, split) not in counts:
                continue
            xs, ys = [], []
            for bin_id in sorted(b for r, s, b in bins if (r, s) == (run, split)):
                values = bins[run, split, bin_id]
                x, y = np.mean(values, axis=0)
                rows.append((run, split, bin_id * 3, x, y, len(values), len(counts[run, split])))
                xs.append(x)
                ys.append(y)
            endpoints.extend(xs)
            label = f'{training_counts[run]:,} · {final_steps[run] // 1000}k'
            ax.plot(xs, ys, 'o-', color=color, markersize=3.5, linewidth=1.45, label=label)
        ax.set(title='Train' if split == 'train' else 'Held-out test', xlabel='Input PSNR (dB)')
        ax.grid(alpha=.27)
    if not endpoints:
        raise ValueError(f'No PSNR observations in {source}')
    lo, hi = 3 * np.floor(min(endpoints) / 3), 3 * np.ceil(max(endpoints) / 3)
    for ax in axes:
        ax.plot([lo, hi], [lo, hi], '--', color='#6b7280', linewidth=1, label='Identity', zorder=0)
        ax.set_xlim(lo, max(hi, lo + 3))
        ax.legend(title='Training chairs · final step', fontsize=8, title_fontsize=8, frameon=False)
    axes[0].set_ylabel('Output PSNR (dB)')
    fig.suptitle('One-step denoising vs. original ShapeNet RGB', fontweight='bold')
    save_figure(fig, output / 'psnr_by_input')
    write_csv(output / 'psnr_bins.csv', [('run', 'split', 'bin_start_db', 'input_psnr_db',
                                         'output_psnr_db', 'chairs_in_bin', 'chairs_evaluated'), *rows])


def main():
    parser = argparse.ArgumentParser(description='Build generalization experiment figures from saved runs')
    parser.add_argument('--run-prefix', default=PREFIX)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--psnr-csv', type=Path, help='Only plot the completed one-step PSNR sweep')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.psnr_csv:
        psnr_figure(args.psnr_csv, args.output_dir)
        return
    runs = [Path(f'{args.run_prefix}_{name}') for name in RUNS]
    counts = [len((run / 'train.txt').read_text().split()) for run in runs]
    configs = [yaml.safe_load((run / 'config.yaml').read_text()) for run in runs]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
    loss_figures(runs, counts, configs, args.output_dir)
    media(runs, counts, args.output_dir)


if __name__ == '__main__':
    main()
