# Conventions

- `README.md` is the entry point, `docs/DESIGN.md` the design, `docs/MEASUREMENTS.md` every measurement and decision.
- Files are in English; the slides and the explanation page are in Chinese. Chat with the user in Chinese or English.
- The problem is fixed: same image as the official renderer (PSNR >= 60 dB), lowest frame time. Measure before claiming a speedup, compare only within
  one job on one GPU, and take numbers from logs in `results/`.
- Heavy work runs through `tools/gpu.sh` (Slurm on gpu4: 5 min per job, 2 submitted jobs per user), never on the login node.
- The user commits.

## Slides and page (`talk/README.md`)

- The user edits the live slides in the browser. Read the live version first, change single slides, and keep the user's wording.
- Introduce every term, setting and step with a picture before using it. Say whether a value is a rule or our setting, and why.
- Every optimization: problem, fix, effect. Pictures carry the content; text is short and plain, without slogans.
- Compared charts share one scale. An ablation removes one part from the final version.
