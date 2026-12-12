"""Plots initial vs final positions from the leapfrog simulation's CSV."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('results/trajectory.csv')
by_step = defaultdict(list)
with path.open(newline='') as f:
    for row in csv.DictReader(f):
        by_step[int(row['step'])].append((float(row['x']), float(row['y'])))
steps = sorted(by_step)
fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
all_xy = [p for s in (steps[0], steps[-1]) for p in by_step[s]]
lim = 1.08 * max(1.0, max(abs(v) for p in all_xy for v in p))
for ax, s in zip(axes, (steps[0], steps[-1])):
    p = by_step[s]
    ax.scatter([x for x, y in p], [y for x, y in p], s=4, alpha=.5)
    ax.set(xlim=(-lim,lim), ylim=(-lim,lim), aspect='equal',
           xlabel='x', ylabel='y', title=f'Step {s} ({len(p)} sampled particles)')
output = Path('results/trajectory.png')
fig.savefig(output, dpi=180)
print(f'Saved {output}')
