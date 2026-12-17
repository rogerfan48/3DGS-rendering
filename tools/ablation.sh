#!/bin/bash
# ablation.sh <out dir> <binary in build/>...: versions of the renderer on the same GPU, one job per scene (SCENES="..." for some only)
export ROOT=$(cd "$(dirname "$0")/.." && pwd) OUT=$(readlink -m "$1")
shift
export BINS="$*"
mkdir -p "$OUT"
run() {
    $ROOT/tools/gpu.sh bash -c "for res in std 4k; do for b in $BINS; do echo version,\$b
        $ROOT/build/\$b --res \$res --repeat 3 --ref $ROOT/data/refs --profile $ROOT/data/scenes/$1; done; done" 2>&1 | grep -v "^srun: job" > "$OUT/$1.log"
}
export -f run
printf '%s\n' ${SCENES:-bicycle flowers garden stump treehill bonsai counter kitchen room train truck drjohnson playroom} | xargs -P 2 -I{} bash -c 'run {}'
