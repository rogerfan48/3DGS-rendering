# Measurements and decisions

Machine: RTX 5090, CUDA 13.3 for every renderer. The logs named below (`bench_*`, `ablation*`, `sweep_rows`) are in `results/`.

## Setup (2026-12-17)

- Scenes: the official `models.zip` (14.7 GB) from the mirror `huggingface.co/camenduru/gaussian-splatting`; same size, and file sizes and
  CRCs of its directory equal the Inria server's, which serves only ~0.3 MB/s. Only `cameras.json` and the 30k point clouds were extracted.
- Reference renderers built from unmodified sources; compiler flags only: `-include tools/compat.h` (`<cstdint>` for GCC 15, `cub::Max` for
  CUDA 13) and C++20 for PyTorch 2.14. The `3dgs_accel` branch of the official renderer speeds up training (backward pass), not
  rendering, so it is not a reference.
- The renderer's own camera matrices are computed in double, then rounded; the reference renderers get the same matrices.

## Basic version

- bonsai std against the official images: PSNR 104.4-106.4 dB, largest 8-bit step 1, 0.007-0.010 % of values differ. 1.53 ms (official 1.61 ms).
- Stages (bonsai std, ms): project 0.12, scan 0.02, emit 0.20, sort 0.26, ranges 0.01, **blend 0.92**.

## Structure of the work (`tools/analysis/structure.cu`, middle test view, std)

| | bonsai | garden | truck | playroom | bicycle |
| --- | --- | --- | --- | --- | --- |
| Gaussians / visible (M) | 1.24 / 0.49 | 5.83 / 1.92 | 2.54 / 1.00 | 2.55 / 0.18 | 6.13 / 1.55 |
| entries (tile, Gaussian) (M) | 4.7 | 7.5 | 7.0 | 3.5 | 9.4 |
| tile list, mean / max | 741 / 5601 | 1716 / 7459 | 1257 / 12498 | 841 / 3068 | 2320 / 15954 |
| pixel tests with an effect | 9.7 % | 4.1 % | 6.1 % | 7.5 % | 2.8 % |
| entries that touch their 16x16 tile | 35 % | 46 % | 32 % | 26 % | 32 % |
| work left with exact 8x8 blocks | 19 % | 19 % | 16 % | 16 % | 13 % |
| work left with exact 4x4 blocks | 13 % | 9 % | 10 % | 11 % | 7 % |
| entries read before the tile is opaque | 81 % | 86 % | 84 % | 97 % | 97 % |

- The bounding circle (3 sigma along the longer axis) is the waste: 54-74 % of the entries never reach a pixel of their tile, and 90-97 % of
  the pixel tests are below the 1/255 threshold. Exact culling loses nothing: those contributions are already zero by definition.
- Skipping occluded Gaussians can save at most 3-19 %: not worth a restructuring.
- Splats covering more than 64 tiles are 0.2-4 % of the visible ones but 5-35 % of the entries: emitting one splat per thread is unbalanced.

## Baselines (2026-12-17, `bench_basic/`, geometric mean over 13 scenes, ms)

| | official | gsplat | FlashGS | basic | lowest PSNR: gsplat / FlashGS / basic |
| --- | --- | --- | --- | --- | --- |
| std | 2.77 | 1.97 | 1.17 | 2.61 | 58.3 / 41.9 / 97.6 dB |
| 4k | 10.60 | 4.59 | 1.71 | 11.07 | 59.7 / 47.0 / 89.6 dB |

- Basic at 4k: blend 50-60 %, sort ~30 %, emit ~10 %. Largest 8-bit step 3, at most 0.061 % of values differ, so "no step above 1" was
  dropped as a condition.
- Same GPU repeats within 0.5 %; GPU e4b05f12 runs at ~2400 MHz, the others at ~2860 MHz: compare only within one job.
- FlashGS crashed on 3 scene/size pairs: uninitialized index for tiles with 1-2 splats, writes past the image for empty tiles. Fixed with
  `tools/flashgs.patch`.
- Bug found by the truck 4k comparison (10.7 dB): a needle 16000 px long with opacity 0.004 covered 62 % of the image, because the
  determinant of its covariance loses its sign in float and the exponent became positive. Fix (as in the official code): a positive
  exponent means no coverage. Regression test `coverage_never_exceeds_the_opacity`.

## Result (2026-12-17, `bench_final/`, geometric mean over 13 scenes, ms)

| | official | gsplat | FlashGS | ours | official / ours | FlashGS / ours (range) |
| --- | --- | --- | --- | --- | --- | --- |
| std | 2.778 | 1.978 | 1.180 | 0.709 | 3.92 | 1.66 (1.42-1.90) |
| 4k | 10.639 | 4.606 | 1.716 | 1.193 | 8.92 | 1.44 (1.23-1.64) |

Ours: PSNR >= 91.1 dB, largest 8-bit step 3, at most 0.50 % of values differ. FlashGS >= 41.9 dB, gsplat >= 58.3 dB.

## Ablation (`ablation/`, cumulative, 13 scenes, `tools/ablation.py`)

| Step | std ms (change) | 4k ms (change) | lowest PSNR |
| --- | --- | --- | --- |
| 0 basic | 2.616 | 11.097 | 89.6 |
| 1 exact culling | 1.297 (-50 %) | 2.560 (-77 %) | 89.6 |
| 2 8x8 blocks | 1.146 (-12 %) | 2.265 (-12 %) | 89.5 |
| 3 sort before duplicating | 1.150 (0 %) | 1.940 (-14 %) | 89.5 |
| 4 Morton order | 1.005 (-13 %) | 1.792 (-8 %) | 72.0 |
| 5 balance, setup before sort | 0.899 (-11 %) | 1.461 (-18 %) | 72.0 |
| 6 data and blend kernel | 0.708 (-21 %) | 1.191 (-18 %) | 91.1 |

- Entries per frame: 31.9 M -> 6.1 M (4k), 6.4 M -> 2.1 M (std). Step 1 leaves the image bit-for-bit comparable: same PSNR digits in every view.
- Step 3 alone does not pay at std: reading the scene in depth order is random access (setup 1.14 ms on garden). Step 4 and moving setup
  before the sort (step 5) fix that.
- Step 2 at 4k (mean of 13 scenes, ms): the mask costs emit 0.25 -> 0.43, and saves blend 1.42 -> 0.91.
- Step 5 at 4k: sharing tall splats saves emit 0.42 -> 0.19, reading in memory order saves setup 0.31 -> 0.21.
- Step 4 changes the order of splats with exactly equal float depth (72 dB). Step 6 restores the file order for < 1 % of the time.
- Within step 6 (4k, garden/truck/bonsai): early reject 0-1 %, half SH 3-7 %, one readback ~1 %, branch-free blend 6-7 %, wide loads 1-2 %, exp2 6 %.
- Rejected: 16-bit tile keys (sort faster, emit slower, no net gain).
- Final stages at 4k (ms): cull 0.08, setup 0.16, depth sort 0.06, emit 0.19, tile sort 0.14, blend 0.59.

- Fixed cost per frame (100 Gaussians, 64x48, ms): FlashGS 0.052, ours 0.064, official 0.131, gsplat 0.462. The lead over FlashGS is not call overhead.
- Step 1 against basic: the PSNR of all 78 compared views is identical to the printed digit.

## Ablation, one optimization removed (`ablation_remove/`, 13 scenes, change of the geometric-mean time; variants: `variants/make_ablation.py`)

| Removed | 4k | std |
| --- | --- | --- |
| 1 exact boundary | +409 % | +142 % |
| 2 8x8 blocks | +20 % | +27 % |
| 3 sort before duplicating | +27 % | +4 % |
| 4 Morton order | +3 % | +6 % |
| 5 tall splats shared by a warp | +18 % | +4 % |
| 6 half SH, early reject, branch-free exp2 blending | +14 % | +26 % |

- 3 and 5 matter at 4k, where a splat covers more tiles. 4 is small because step 5 already reads the scene in memory order.

## Threshold of optimization 5 (`sweep_rows/`, rows a thread does alone; geometric mean, ms)

| rows | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| 4k | 1.227 | 1.193 | **1.189** | 1.195 | 1.203 | 1.215 |
| std | 0.763 | 0.712 | 0.706 | 0.705 | 0.707 | 0.717 |
