"""Summarize ablation.sh logs: per version, geometric-mean frame time, mean stage times and lowest PSNR."""
import glob, re, sys
from collections import defaultdict
from math import exp, log

ms, stages, psnr, entries, order = defaultdict(list), defaultdict(lambda: defaultdict(float)), defaultdict(list), defaultdict(list), []
files = glob.glob(f"{sys.argv[1]}/*.log")
for path in files:
    for line in open(path):
        f = line.strip().split(",")
        if f[0] == "version":
            v = f[1]
            if v not in order: order.append(v)
        if f[0] == "splat": ms[v, f[2]].append(float(f[5]))
        if f[0] == "ref": psnr[v, f[2]].append(float(re.search(r"psnr ([\d.]+)", line)[1]))
        if f[0] == "stages":
            entries[v, f[2]].append(float(re.search(r"entries ([\d.]+)M", line)[1]))
            for s in f[4:]: stages[v, f[2]][s.rsplit(" ", 1)[0]] += float(s.rsplit(" ", 1)[1]) / len(files)
for res in ("std", "4k"):
    first = last = None
    for v in order:
        g = exp(sum(map(log, ms[v, res])) / len(ms[v, res]))
        first, prev, last = first or g, last or g, g
        print(f"{res:4s}{v:16s}{len(ms[v, res]):3d} scenes {g:8.3f} ms {100 * (g / prev - 1):+6.1f} % {first / g:6.2f}x  PSNR >= {min(psnr[v, res]):5.1f}  entries {sum(entries[v, res]) / len(files):6.2f}M  "
              + " ".join(f"{k} {t:.3f}" for k, t in stages[v, res].items()))
