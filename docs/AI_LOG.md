# AI-interaction log

How the project was developed with Claude Code, in order.

1. User: choose topic 2 (3DGS renderer); goal is the presentation (problem, motivation, optimizations, their effect, ablation); set up the
   repository, evaluation cases, unit tests, profiling, then optimize. Agent: set up scenes, reference renderers, the basic version with
   unit tests, and measured where the work goes before proposing optimizations.
2. User: finish in 1-2 days; keep the problem as simple as hw1-4, fix the hard condition now (same image as the official one), extensions only
   if time is left, slide tool is free. Agent: one sentence, one condition (PSNR >= 60 dB), one score (ms per frame); slides as .pptx.
3. Agent: proposed and measured each optimization separately, kept a snapshot of each step, and reverted the one without a net gain. Two image
   errors were found by comparing with the official renderer, not by speed tests: the needle-shaped splat, and the order of equal depths.
4. User: reviewed the explanation page. Remove what does not serve the story (our own early bug), add a real ablation (remove one), same axis for
   both sizes, plain wording. Agent: built six variants that each lack one optimization, measured them on all scenes, rewrote the page.
5. User: terms, settings and steps appear in the slides without context; each optimization must say the problem, the fix and the effect. Agent:
   reordered the slides around first use of each term, rebuilt the optimization slides as problem, fix, effect, and measured the one constant
   that had no evidence (4 rows).
6. User: later additions made the slides wordy; remove subtitles and captions that only repeat the title or the chart, explain what optimization 2
   saves. Agent: proposed the changes slide by slide, then shortened them, moved details to the speaker notes and the explanation page, and added
   the measured cost and gain of the block mask.
7. User: the slides and the page use the Morton curve without saying what it is (the user supplied a definition), and the last slide must not credit one
   optimization. Agent: added the definition and a figure of the bit interleaving to both; the last slide now relates the optimizations to homework 1-4.
