#!/bin/bash
# make_references.sh [scene...]: renders the ground truth with the official renderer into data/refs (3.6 GB for all scenes)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for s in ${@:-bicycle flowers garden stump treehill bonsai counter kitchen room train truck drjohnson playroom}; do
    "$ROOT"/tools/gpu.sh bash -c "cd $ROOT/tools; LD_LIBRARY_PATH= ../third_party/venv/bin/python baselines.py official std 4 $s
                                  LD_LIBRARY_PATH= ../third_party/venv/bin/python baselines.py official 4k 2 $s"
done
