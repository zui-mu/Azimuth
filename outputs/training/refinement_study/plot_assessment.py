"""Render descriptive assessment figures from completed, cached results only."""
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parent
# Append so the established runtime NumPy retains priority over optional plot deps.
sys.path.append(str(STAGE / 'deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

source = STAGE / 'results/assessment/summary.json'
report = json.loads(source.read_text(encoding='utf-8'))
assert report['complete'] and report['role'] == 'assessment' and report['case_count'] == 48
cases = report['cases']
assert len(cases) == 48
poses = sorted({row['pose_id'] for row in cases})
assert len(poses) == 6 and all(sum(r['pose_id'] == p for r in cases) == 8 for p in poses)
metric = lambda row, variant, key: row['variants'][variant]['metrics'][key]
raw = np.array([metric(r, 'raw', 'mean_13_joint_mm') for r in cases])
contact = np.array([metric(r, 'contact', 'mean_13_joint_mm') for r in cases])
worse, better = int((contact > raw).sum()), int((contact < raw).sum())
variants = ['raw', 'image_only', 'collision', 'contact']
joint_means = np.array([np.mean([metric(r, v, 'mean_13_joint_mm') for r in cases]) for v in variants])
mesh_means = np.array([np.mean([metric(r, v, 'mesh_mpvpe_mm') for r in cases]) for v in variants])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 15,
                     'axes.labelsize': 12, 'axes.edgecolor': '#b3bfca', 'text.color': '#192f42',
                     'axes.labelcolor': '#192f42', 'xtick.color': '#485c6c', 'ytick.color': '#485c6c',
                     'figure.facecolor': '#f8fafc', 'axes.facecolor': '#ffffff',
                     'savefig.facecolor': '#f8fafc'})
fig, (ax, bars) = plt.subplots(1, 2, figsize=(14.8, 7.7), gridspec_kw={'width_ratios': [1.2, 1]})
fig.subplots_adjust(left=.075, right=.97, bottom=.30, top=.77, wspace=.25)
fig.text(.075, .93, f'Contact refinement worsens 3D accuracy in {worse} of 48 cases', fontsize=21, weight='bold')
fig.text(.075, .88, 'Fresh-camera assessment  |  48 cases = 6 known poses × 8 held-out camera triples', fontsize=13, color='#4b6274')
colors = ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#8a6810', '#513bb4']
markers = ['o', 's', '^', 'D', 'P', 'v']
for pose, color, marker in zip(poses, colors, markers):
    indices = [i for i, r in enumerate(cases) if r['pose_id'] == pose]
    ax.scatter(raw[indices], contact[indices], s=65, c=color, marker=marker,
               alpha=.88, edgecolors='white', linewidths=.8, label=pose, zorder=3)
xmax = np.ceil(raw.max() / 10) * 10 + 5
ymax = np.ceil(max(contact.max(), xmax) / 20) * 20
ax.plot([0, xmax], [0, xmax], linestyle='--', color='#708394', linewidth=1.6, zorder=2)
ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel='Raw initializer: 13-joint error (mm)',
       ylabel='Contact refinement: 13-joint error (mm)')
ax.set_title(f'Paired cases: {worse}/48 worsen, {better}/48 improve', loc='left', pad=15, weight='bold')
ax.text(.98, .95, 'Above dashed line: refinement is worse', transform=ax.transAxes,
        ha='right', va='top', fontsize=10, color='#5e7181')
ax.text(xmax * .78, xmax * .78 + ymax * .035, 'Equal error', rotation=0, fontsize=10, color='#5e7181')
ax.grid(axis='both', color='#e8edf1', linewidth=.8, zorder=0)
ax.legend(loc='upper left', bbox_to_anchor=(-.01, -.20), ncol=3, frameon=False,
          columnspacing=1.4, handletextpad=.35, fontsize=10)

y = np.arange(4)
bars.barh(y-.17, joint_means, height=.29, color='#234e70', label='13-joint error')
bars.barh(y+.17, mesh_means, height=.29, color='#51a8a0', label='Mesh vertex error')
for index, (joint, mesh) in enumerate(zip(joint_means, mesh_means)):
    bars.text(joint+1.0, index-.17, f'{joint:.1f}', va='center', fontsize=11, color='#234e70')
    bars.text(mesh+1.0, index+.17, f'{mesh:.1f}', va='center', fontsize=11, color='#337c76')
bars.set_yticks(y, ['Raw', 'Image only', 'Collision', 'Contact'])
bars.set(xlim=(0, max(joint_means.max(), mesh_means.max())+13), xlabel='Mean error over all 48 cases (mm)')
bars.invert_yaxis()
bars.set_title('Four variants, same cases', loc='left', pad=15, weight='bold')
bars.grid(axis='x', color='#e8edf1', linewidth=.8)
bars.set_axisbelow(True)
bars.legend(loc='upper left', bbox_to_anchor=(-.02, -.20), ncol=2, frameon=False, fontsize=10)
for a in (ax, bars):
    a.spines[['top', 'right']].set_visible(False)
    a.tick_params(length=0, pad=7)

fig.text(.075, .10, 'Scope: held-out camera IDs on six historical training poses. This does not test unseen poses or real photographs.',
         fontsize=10.8, color='#4b6274')
fig.text(.075, .065, 'Descriptive paired observations and case means; no confidence-interval or causal claims. Source: completed assessment results.',
         fontsize=10.8, color='#4b6274')
destination = STAGE / 'results/assessment_comparison.png'
fig.savefig(destination, dpi=160)
plt.close(fig)
print(json.dumps({'output': str(destination), 'contact_worse': worse, 'contact_better': better,
                  'means_13_joint_mm': dict(zip(variants, joint_means.tolist())),
                  'means_mesh_vertex_mm': dict(zip(variants, mesh_means.tolist())),
                  'numpy_path': np.__file__}, indent=2))
