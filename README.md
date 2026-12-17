# Fast 3D Gaussian Splatting Rendering on a Single GPU

A CUDA renderer for 3D Gaussian Splatting (3DGS) scenes that produces the image of the official renderer in a fraction of the time.
Final project of CS542200 Parallel Programming, National Tsing Hua University, 2026, Group 6.

![The garden scene, rendered by this program](talk/page/img/orbit.jpg)

## Results

Frame time in milliseconds on one NVIDIA RTX 5090, geometric mean over the 13 scenes of the 3DGS paper. Lower is better.

| Renderer | 4K | Paper resolution | Lowest PSNR to the official image |
| --- | ---: | ---: | ---: |
| Official renderer (SIGGRAPH 2023) | 10.64 | 2.78 | reference |
| gsplat 1.5.3 | 4.61 | 1.98 | 58.3 dB |
| FlashGS (CVPR 2025) | 1.72 | 1.18 | 41.9 dB |
| **This project** | **1.19** | **0.71** | **91.1 dB** |

At 4K this is 8.9 times faster than the official renderer and 1.44 times faster than FlashGS, and it is the fastest of the four in every scene. No
contributing computation is removed: the remaining differences, at most 3 of 255 levels, come from floating-point rounding and 16-bit colour data.

## Method

In the official algorithm, more than 90 % of the per-pixel work has no effect on the image. Six optimizations remove that work and make the rest cheaper:

| | Optimization | Slowdown at 4K when removed |
| --- | --- | ---: |
| 1 | Exact ellipse boundary instead of a bounding square | +409 % |
| 2 | 8x8 sub-blocks inside each 16x16 tile | +20 % |
| 3 | Sort by depth before duplicating into tiles | +27 % |
| 4 | Morton order in memory | +3 % |
| 5 | Load balancing of large ellipses within a warp | +18 % |
| 6 | Compact data and a branch-free inner loop | +14 % |

[`docs/DESIGN.md`](docs/DESIGN.md) explains the pipeline and each optimization. [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md) has all measurements.

## Requirements

- An NVIDIA GPU of the Blackwell generation (compute capability 12.0). For another one, change `-arch` in the `Makefile`.
- CUDA Toolkit 13.x (`CUDA_HOME`, default `/usr/local/cuda-13.3`) and GCC with C++20 and OpenMP.
- Python 3.10 or later for the scripts. The comparison with other renderers also needs [uv](https://docs.astral.sh/uv).
- Disk space: 10 GB for the scenes, 4 GB for the reference images, 6 GB for the other renderers.

`tools/gpu.sh` runs a command on a GPU through Slurm, or directly where Slurm is not installed.

## Quick start

```sh
make                                                    # build/splat and build/unit
tools/fetch_scenes.py garden                            # one scene, 1.4 GB; without a name, all 13
tools/gpu.sh build/unit                                 # unit tests
tools/gpu.sh build/splat --res 4k --view 0 --out . data/scenes/garden    # writes garden_4k_0.ppm
```

`build/splat [options] <scene folder>...` renders the test views of each scene and prints `splat,scene,size,resolution,views,mean ms,min ms,max ms`.

| Option | Meaning |
| --- | --- |
| `--res std\|4k` | paper resolution (default) or 3840 pixels wide |
| `--view <i>` | only this test view |
| `--out <folder>` | write the images as PPM |
| `--ref <folder>` | compare with reference images: PSNR, largest difference, share of differing values |
| `--profile` | time of every step |
| `--repeat <n>` | timed frames per view (default 5) |

## Reproducing the evaluation

```sh
tools/fetch_scenes.py                                   # all scenes
tools/setup_references.sh                               # official renderer, gsplat and FlashGS, in third_party/
tools/make_references.sh                                # images of the official renderer, in data/refs/
make variants                                           # every optimization step and ablation variant

tools/bench.sh build/splat out/bench                    # comparison of the four renderers
python3 tools/summary.py out/bench
tools/ablation.sh out/steps splat_basic splat_1cull splat_2blocks splat_3sort splat_morton splat_4balance splat_final
tools/ablation.sh out/removed splat_final splat_no1_boundary splat_no2_blocks splat_no3_sortfirst splat_no4_morton splat_no5_balance splat_no6_data
python3 tools/ablation.py out/steps
```

Times are comparable only within one run of a script, which keeps all programs of a scene on the same GPU.

The logs behind the published numbers are in `results/`:

| Folder | Content | Print with |
| --- | --- | --- |
| `bench_final` | comparison of the four renderers | `python3 tools/summary.py results/bench_final` |
| `ablation` | optimizations added one by one | `python3 tools/ablation.py results/ablation` |
| `ablation_remove` | one optimization removed | `python3 tools/ablation.py results/ablation_remove` |
| `sweep_rows` | row threshold of optimization 5 | `python3 tools/ablation.py results/sweep_rows` |
| `bench_basic` | the basic version against the other renderers | `python3 tools/summary.py results/bench_basic` |
| `workload` | share of contributing work in the basic version | text file |

## Repository

| Path | Content |
| --- | --- |
| `src/` | the renderer: `renderer.cu` (GPU pipeline), `splat.cuh` (mathematics), `scene.cc` (loading), `main.cu` (program), `render_cpu.cu` (CPU reference) |
| `tests/` | unit tests |
| `variants/` | source of every optimization step; generator of the ablation variants |
| `tools/` | downloads, setup, benchmarks, analysis |
| `results/` | measurement logs |
| `docs/` | design, measurements, AI-interaction log |
| `talk/` | slides and illustrated explanation; see [`talk/README.md`](talk/README.md) |
| `data/`, `third_party/`, `build/`, `local/` | downloaded or generated, not under version control |

## Limitations

- Rendering only; scenes must be trained with another program.
- The scene and its tile entries must fit in GPU memory (the largest test scene has 6.1 million Gaussians).
- Tested on the RTX 5090 only.

## References and third-party material

- B. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023. Pretrained scenes and
  [reference renderer](https://github.com/graphdeco-inria/diff-gaussian-rasterization); their licence permits non-commercial research and evaluation.
- [gsplat](https://github.com/nerfstudio-project/gsplat), the Nerfstudio project.
- [FlashGS](https://github.com/InternLandMark/FlashGS), CVPR 2025, MIT licence. `tools/flashgs.patch` fixes two out-of-bounds accesses that crash it on some scenes.

None of these are included here; the scripts download them from their sources.
