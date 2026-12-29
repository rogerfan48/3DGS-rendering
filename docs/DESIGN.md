# Design

## Problem

Input: a trained 3D Gaussian Splatting scene, 1 to 6 million semi-transparent ellipsoids ("Gaussians"), and a camera. Output: the image.
One condition: PSNR to the official renderer's image of at least 60 dB. Score: milliseconds per frame.

Each Gaussian has a position, a covariance (its shape), an opacity and 48 spherical-harmonics coefficients (its colour, which depends on the viewing
direction). It projects to an ellipse on the image. A pixel blends the ellipses that cover it from near to far until less than 1e-4 of the light
gets through. A contribution below 1/255 counts as zero, so every ellipse has an exact boundary.

## Basic version: the official algorithm

The image is cut into tiles of 16x16 pixels, as in the official renderer.

| Step | Work |
| --- | --- |
| Project | every Gaussian: centre, shape, depth, colour, and the square around the circle of 3 standard deviations |
| Emit | one entry (tile, depth, Gaussian) for every tile the square touches |
| Sort | radix sort of all entries by tile, then depth |
| Ranges | first and last entry of every tile in the sorted array |
| Blend | one block per tile, one thread per pixel |

90 to 97 % of its pixel tests contribute nothing: the square around a long thin ellipse is mostly empty, and every entry is tested by 256 pixels.

## Final version

| Step | Work |
| --- | --- |
| Cull | a 16-byte test (position, bound of the standard deviation) rejects Gaussians outside the image before anything else is read |
| Setup | visible Gaussians in memory order: ellipse, colour, a 32-byte record for blending, number of tiles |
| Depth sort | radix sort of the visible Gaussians; equal depths follow the order of the scene file, as in the official renderer |
| Emit | entries in order of depth: the tiles the ellipse reaches, and a 4-bit mask of the 8x8 blocks it reaches |
| Tile sort | radix sort by tile only. It is stable, so each tile stays in order of depth. Then the ranges |
| Blend | 128 threads per tile: one warp per 8x8 block, two pixels per thread, visiting only the entries whose mask has its block |

## The six optimizations

1. **Exact boundary** (`columns`, `row_span` in `src/splat.cuh`). An ellipse is convex, so in one row of tiles it reaches one contiguous run. The two
   ends come from a quadratic equation; no tile is tested. The removed entries are zero by definition, so the image does not change.
2. **8x8 blocks** (`RowSpan::blocks`, `blend_kernel`). The same formula on half rows tells which of the four blocks of a tile are reached.
3. **Sort before duplicating** (`rank_kernel`, `emit_kernel`). Depth is sorted once per Gaussian instead of once per entry.
4. **Morton order** (`sort_by_position` in `src/scene.cc`). A Morton curve is a space-filling curve: interleaving the bits of x, y
   and z gives one integer, and Gaussians that are close in space mostly get close integers. They are stored in that order, once at load time.
5. **Load balance** (`count_tiles`, `emit_kernel`). A thread handles an ellipse of up to 4 tile rows alone. A taller one is shared by the 32 threads of
   the warp, one row each, after all small ones are done. The threshold was measured (`results/sweep_rows`).
6. **Less data, no branches** (`HalfSh`, `certainly_outside`, `blend_kernel`). Colour coefficients in half precision, the early test of Cull, and an
   inner loop without branches that uses the GPU's base-2 exponential.

| Steps added one by one | Source | Binary |
| --- | --- | --- |
| basic version | `variants/steps/basic` | `splat_basic` |
| + 1 | `variants/steps/1cull` | `splat_1cull` |
| + 2 | `variants/steps/2blocks` | `splat_2blocks` |
| + 3 | `variants/steps/3sort` | `splat_3sort` |
| + 4 | `variants/steps/morton` | `splat_morton` |
| + 5 (and Setup before the depth sort) | `variants/steps/4balance` | `splat_4balance` |
| + 6, the final version | `src` | `splat_final` |

`variants/make_ablation.py` builds the final version without optimization N (`splat_no<N>_*`) by patching copies of `src/`.

## Evaluation

- The 13 pretrained scenes of the 3DGS paper, with its test cameras (every 8th by name, 16 to 39 per scene).
- Two sizes: `4k` (3840 pixels wide) and `std`, the evaluation size of the paper (1.0 to 1.6 million pixels).
- Frame time: the GPU is synchronized before and after a frame; median of 5 frames after a warm-up, mean over the views, geometric mean over the scenes.
- Quality: 4 views per scene at `std` and 2 at `4k` against the official images (78 in total).
- All renderers of a scene run in one job on one GPU, because cards of the same model differed by up to 16 % in clock speed.

## Correctness

`tests/unit.cu` checks the mathematics against independent definitions (projection against finite differences, covariance against quaternion rotation,
orthonormality of the spherical harmonics) and the GPU pipeline against `src/render_cpu.cu`, a direct implementation without any optimization.
