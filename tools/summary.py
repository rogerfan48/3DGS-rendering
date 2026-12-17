"""Summarize bench.sh logs: frame times per scene and geometric-mean ratios to each reference renderer."""
import glob, os, re, sys
from collections import defaultdict
from math import exp, log

NAMES = ["official", "gsplat", "flashgs", "splat"]
ms, psnr, step, differ = {}, defaultdict(list), defaultdict(list), defaultdict(list)
for path in glob.glob(f"{sys.argv[1]}/*.log"):
    for line in open(path):
        f = line.strip().split(",")
        if f[0] in NAMES and len(f) == 8: ms[f[0], f[1], f[2]] = float(f[5])
        if f[0] == "psnr": psnr[f[1], f[3]].append(float(f[5]))
        if f[0] == "ref":
            v = [float(x) for x in re.findall(r"[\d.]+", ",".join(f[4:]))]
            psnr["splat", f[2]].append(v[0]); step[f[2]].append(v[1]); differ[f[2]].append(v[2])
gmean = lambda v: exp(sum(map(log, v)) / len(v))
for res in ("std", "4k"):
    scenes = sorted({s for (_, s, r) in ms if r == res}, key=lambda s: -ms["official", s, res])
    print(f"\n{res:10s}" + "".join(f"{n:>10s}" for n in NAMES) + "   official/ours  gsplat/ours  flashgs/ours")
    for s in scenes:
        t = [ms[n, s, res] for n in NAMES]
        print(f"{s:10s}" + "".join(f"{x:10.3f}" for x in t) + "".join(f"{x / t[3]:13.2f}" for x in t[:3]))
    ratio = [gmean([ms[n, s, res] / ms["splat", s, res] for s in scenes]) for n in NAMES[:3]]
    print(f"{'geo. mean':10s}" + "".join(f"{gmean([ms[n, s, res] for s in scenes]):10.3f}" for n in NAMES) + "".join(f"{r:13.2f}" for r in ratio))
    print("PSNR to the official image, lowest: " + ", ".join(f"{n} {min(psnr[n, res]):.1f} dB" for n in NAMES[1:]) +
          f"; ours: largest 8-bit step {max(step[res]):.0f}, at most {max(differ[res]):.3f} % of values differ")
