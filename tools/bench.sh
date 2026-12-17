#!/bin/bash
# bench.sh <splat binary> <out dir> [scene...]: every renderer on the same GPU, one job per scene
export ROOT=$(cd "$(dirname "$0")/.." && pwd) BIN=$(readlink -f "$1") OUT=$(readlink -m "$2")
shift 2
mkdir -p "$OUT"
run() {
    s=$1
    $ROOT/tools/gpu.sh bash -c "cd $ROOT/tools; nvidia-smi --query-gpu=uuid --format=csv,noheader
        for res in std 4k; do
            for r in official gsplat flashgs; do LD_LIBRARY_PATH= ../third_party/venv/bin/python baselines.py \$r \$res 0 $s; done
            $BIN --res \$res --ref $ROOT/data/refs --profile $ROOT/data/scenes/$s
            nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader
        done" 2>&1 | grep -v "^srun: job" > "$OUT/$s.log"
}
export -f run
printf '%s\n' ${@:-bicycle flowers garden stump treehill bonsai counter kitchen room train truck drjohnson playroom} | xargs -P 2 -I{} bash -c 'run {}'
