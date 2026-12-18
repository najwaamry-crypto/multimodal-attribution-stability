"""Reproducible schematic of the ADNI fusion and evaluation workflow."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(15, 7.5))
fig.subplots_adjust(left=.015, right=.985, bottom=.025, top=.975)
ax.set(xlim=(0, 150), ylim=(0, 78))
ax.axis('off')
ink, blue, gray = '#283437', '#39749A', '#E8ECEC'
mri, pet, clin, yellow = '#DCE6F1', '#F5E5CC', '#E2EBD8', '#FFF2CC'


def label(x, y, text, fs=10, bold=False, ha='center', color=ink):
    ax.text(x, y, text, ha=ha, va='center', fontsize=fs, color=color,
            weight='bold' if bold else 'normal', zorder=3)


def box(x, y, w, h, heading, fc=gray, fs=10, body=''):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ink,
                           lw=.85, zorder=2))
    if body:
        label(x+w/2, y+h*.76, heading, fs, bold=True)
        label(x+w/2, y+h*.36, body, fs)
    else:
        label(x+w/2, y+h/2, heading, fs, bold=True)


def wire(points, control=False, arrow=True):
    color = blue if control else ink
    ls = '--' if control else '-'
    for a, b in zip(points, points[1:]):
        assert (a[0] == b[0]) != (a[1] == b[1]), (a, b)
    shaft = points[:-1] if arrow else points
    if len(shaft) > 1:
        xs, ys = zip(*shaft)
        ax.plot(xs, ys, color=color, lw=1.1, ls=ls, zorder=1)
    if arrow:
        ax.add_patch(FancyArrowPatch(
            *points[-2:], arrowstyle='-|>', mutation_scale=10,
            lw=1.1, color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=4))


def dot(x, y, control=False):
    ax.plot(x, y, 'o', ms=3, color=blue if control else ink, zorder=5)


def boundary(x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor='#879092',
                           lw=.9, ls=(0, (4, 3)), zorder=0))


def panel(x, w, title):
    boundary(x, 23, w, 52)
    label(x+.5, 76.6, title, 12, bold=True, ha='left')


panel(1, 44, '(a) Frozen inputs and partitions')
panel(47, 69, '(b) Fusion training and order evaluation')
panel(118, 31, '(c) Model outputs')

box(5, 69, 35, 5, 'ADNI cohort (n = 822)')
wire([(7, 69), (7, 54)], arrow=False)
for y, name, dim, color in [(65, 'MRI', 128, mri), (59, 'FDG-PET', 128, pet),
                            (54, 'Clinical', 32, clin)]:
    label(11, y, name, ha='left')
    for j in range(6):
        ax.add_patch(Rectangle((23+j*1.6, y-1.4), 1.6, 2.8, facecolor=color,
                               edgecolor=ink, lw=.65))
    label(34, y, f'{dim}-d', 9, ha='left')
    wire([(7, y), (10, y)])
    wire([(39, y), (42, y)], arrow=False)
for y in (65, 59):
    dot(7, y)
for y in (59, 54):
    dot(42, y)
wire([(42, 65), (42, 52), (13.5, 52), (13.5, 46)])

box(4, 39, 19, 7, 'Patient-level split')
box(28, 46.5, 15, 5, 'Train 576', mri)
box(28, 32.5, 15, 5, 'Validation 82', clin)
box(28, 25.5, 15, 5, 'Test 164', mri)
wire([(23, 42.5), (25, 42.5)], arrow=False)
wire([(25, 28), (25, 49)], arrow=False)
dot(25, 42.5)
dot(25, 35)
for y in (49, 35, 28):
    wire([(25, y), (28, y)])

box(49, 44, 28, 10, 'Train-only normalization', yellow, 10,
    'Fit on training participants only\nApply unchanged to all splits')
wire([(43, 49), (49, 49)], control=True)
box(49, 57, 19, 6, 'Modality-wise\nprojection', fs=10)
wire([(58, 54), (58, 57)])
for y, color in [(58, clin), (60, pet), (62, mri)]:
    ax.add_patch(Rectangle((70, y-.75), 3, 1.5, facecolor=color,
                           edgecolor=ink, lw=.7, zorder=2))
wire([(68, 60), (70, 60)])

box(49, 66, 30, 7, 'Training', mri, 10,
    'Four seeds: 7, 19, 123, 2026')
wire([(73, 60), (75, 60), (75, 66)])
dot(75, 60)
box(49, 36.5, 29, 6, 'Evaluation orders', yellow, 10, 'All 3! = 6 permutations')
# Route the evaluation branch around the normalization block.
wire([(75, 60), (79, 60), (79, 43), (64, 43), (64, 42.5)])
wire([(78, 39.5), (81, 39.5), (81, 62)], arrow=False)

# Trained configurations share a single interface to checkpoint selection.
boundary(83, 40.5, 29.5, 29)
label(97.75, 67.8, 'Fusion configurations', 10, bold=True)
for y, name, description in [
        (62, 'Mamba-2', 'E01 fixed training order\nE02 randomized each mini-batch'),
        (54, 'Deep Sets', 'E08 standard | E09 matched'),
        (46, 'Transformer', 'T01 positional | T02 no position')]:
    box(85, y-3.5, 25.5, 7, name, fs=9.5, body=description)
    wire([(81, y), (85, y)])
    wire([(114.5, y), (110.5, y)], control=True)
for y in (46, 54):
    dot(81, y)
wire([(79, 71), (114.5, 71), (114.5, 46)], control=True, arrow=False)
for y in (62, 54):
    dot(114.5, y, control=True)

box(83, 24, 32, 13, 'Checkpoint selection', gray, 10,
    'Validation macro-AUC\nReference order\nAll six architectures')
wire([(98, 40.5), (98, 37)], control=True)
wire([(43, 35), (58, 35)], arrow=False)
wire([(58, 35), (83, 35)], control=True)
dot(58, 35)

box(121.5, 57, 25.5, 9, 'Class logits', fs=10,
    body='CN | MCI | Dementia')
box(121.5, 41, 25.5, 9, 'Modality-level attributions', fs=10,
    body='IG: primary')
wire([(115, 30.5), (119, 30.5), (119, 61.5)], control=True, arrow=False)
label(120, 33, 'Selected checkpoints', 9, ha='left', color=blue)
wire([(119, 61.5), (121.5, 61.5)], control=True)
wire([(119, 45.5), (121.5, 45.5)], control=True)
dot(119, 45.5, control=True)

box(4, 5, 54, 14, 'Locked test (n = 164)', mri, 11,
    'E01, E02, E08, E09\nDiagnostic performance | Prediction-order sensitivity\nIG-order sensitivity')
box(64, 5, 81, 14, 'Exploratory validation (n = 82)', clin, 11,
    'All six configurations | Extended attribution analyses (IG; GI method audit)\nCross-seed and reference-sensitivity analyses\nAblation agreement | Progressive deletion')
wire([(35.5, 25.5), (35.5, 19)])
wire([(58, 35), (58, 21), (75, 21), (75, 19)])

wire([(147, 61.5), (148, 61.5), (148, 2), (39, 2), (39, 5)])
wire([(147, 45.5), (148, 45.5)], arrow=False)
dot(148, 45.5)
wire([(107, 2), (107, 5)])
dot(107, 2)
label(5, 2, 'No post-test tuning', 9, ha='left')
label(120, 26, 'Dashed blue: training / checkpoint control', 7.8,
      ha='left', color=blue)

for ext in ('pdf',):
    fig.savefig(OUT / f'fig1_adni_workflow.{ext}',
                dpi=600 if ext == 'png' else 150, facecolor='white')
plt.close(fig)


