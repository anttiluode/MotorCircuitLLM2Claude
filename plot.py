"""Draw results/circle.png (Qwen's compass plane) and results/episodes.png (walked paths).

python3.13 plot.py [results]
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ring import DIRECTIONS

out = sys.argv[1] if len(sys.argv) > 1 else 'results_v3'
COLORS = plt.cm.hsv(np.arange(8) / 8)

p = os.path.join(out, 'sensor.json')
if os.path.exists(p):
    allpos = json.load(open(p))
    s = allpos['positions'][allpos['used']]
    fams = ['test_direct', 'test_indirect']
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, fam in zip(axes, fams):
        pts = np.array([q for k, v in s['families'].items() if k.startswith(fam) for q in v['points']])
        for d in range(8):
            sel = pts[:, 2] == d
            # plot east to the right, north up
            ax.scatter(pts[sel, 1], pts[sel, 0], s=14, color=COLORS[d], label=DIRECTIONS[d], alpha=.75)
            m = pts[sel, :2].mean(0)
            ax.annotate(DIRECTIONS[d], (m[1], m[0]), fontsize=9, weight='bold', ha='center')
        ax.axhline(0, color='0.85', lw=.8)
        ax.axvline(0, color='0.85', lw=.8)
        ax.set_aspect('equal')
        ax.set_title(f'{fam.replace("test_", "")} wording, held-out objects')
        ax.set_xlabel('east axis')
        ax.set_ylabel('north axis')
    fig.suptitle(f'Qwen3-1.7B compass plane at block {s["block"]} ({allpos["used"]} position)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'circle.png'), dpi=130)
    print('wrote circle.png')

p = os.path.join(out, 'episodes.json')
if os.path.exists(p):
    s = json.load(open(p))
    arms = list(s)
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.8))
    for ax, arm in zip(np.atleast_1d(axes), arms):
        v = s[arm]
        for e in v['episodes']:
            path = np.array(e['path'])
            c = 'tab:green' if e['success'] else 'tab:red'
            ax.plot(path[:, 0], path[:, 1], color=c, lw=.9, alpha=.7)
            ax.plot(*e['target'], marker='*', color=c, ms=7, alpha=.8)
        ax.plot(0, 0, 'ko', ms=4)
        ax.set_aspect('equal')
        ax.set_xlim(-9, 9)
        ax.set_ylim(-9, 9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{arm}\n{v["success"]}/{v["n"]} reached', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'episodes.png'), dpi=130)
    print('wrote episodes.png')
