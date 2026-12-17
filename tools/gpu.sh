#!/bin/bash
# gpu.sh <command...>: run on one NVIDIA GPU, through Slurm where there is one
command -v srun > /dev/null || exec "$@"
exec srun -p "${GPU_PARTITION:-nvidia}" -N1 -n1 -c2 --gres=gpu:nvidia:1 --time="${GPU_MINUTES:-5}" "$@"
