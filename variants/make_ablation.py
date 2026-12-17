"""Builds src/ with one optimization removed (build/splat_no*) and with other thresholds of optimization 5 (build/splat_rows_*).

Each variant is a patched copy of the sources in build/ablation/<name>/."""
import os, shutil, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, S, M = "src/renderer.cu", "src/splat.cuh", "src/main.cu"
def make(name, edits):
    d = f"{ROOT}/build/ablation/{name}"
    shutil.copytree(f"{ROOT}/src", f"{d}/src", dirs_exist_ok=True); shutil.copy(f"{ROOT}/Makefile", d)
    for f, a, b in edits:
        t = open(f"{d}/{f}").read()
        assert a in t, f"{name}: src/ no longer contains {a[:70]!r}"
        open(f"{d}/{f}", "w").write(t.replace(a, b))
    subprocess.run(["make", "-s", "build/splat"], cwd=d, check=True)
    shutil.copy(f"{d}/build/splat", f"{ROOT}/build/splat_{name}"); print("built", name, flush=True)


make("no1_boundary", [(S, "o->exact = det > 1e-5f * xx * yy;", "o->exact = false;")])
make("no2_blocks", [(R, "entry[out] = r.blocks(x) << kSlotBits | slot;", "entry[out] = 15u << kSlotBits | slot;")])
make("no3_sortfirst", [
    (R, "Buffer<uint32_t> tile_key, sorted_tile, entry, sorted_entry;", "Buffer<uint64_t> tile_key, sorted_tile;\n    Buffer<uint32_t> entry, sorted_entry;"),
    (R, "uint32_t slot, int out, uint32_t *tile, uint32_t *entry) {", "uint32_t slot, int out, uint64_t *tile, uint32_t *entry, uint32_t depth) {"),
    (R, "tile[out] = row * grid_x + x,", "tile[out] = (uint64_t)(row * grid_x + x) << 32 | depth,"),
    (R, "                            uint32_t *tile, uint32_t *entry) {", "                            uint64_t *tile, uint32_t *entry, const uint32_t *depth) {"),
    (R, "grid_x, slot, out, tile, entry);", "grid_x, slot, out, tile, entry, depth[slot]);"),
    (R, "its_slot, its_out + before, tile, entry);", "its_slot, its_out + before, tile, entry, depth[its_slot]);"),
    (R, "ranges_kernel(int entries, const uint32_t *tile,", "ranges_kernel(int entries, const uint64_t *key,"),
    (R, "    if (i == 0 || tile[i] != tile[i - 1]) range[tile[i]].x = i;\n    if (i == entries - 1 || tile[i] != tile[i + 1]) range[tile[i]].y = i + 1;", "    uint32_t t = key[i] >> 32;\n    if (i == 0 || t != key[i - 1] >> 32) range[t].x = i;\n    if (i == entries - 1 || t != key[i + 1] >> 32) range[t].y = i + 1;"),
    (R, "auto sort = [&](const Buffer<uint32_t> &key, Buffer<uint32_t> &key_out,", "auto sort = [&]<class Key>(const Buffer<Key> &key, Buffer<Key> &key_out,"),
    (R, "    if (visible) sort(b->depth, b->sorted_depth, b->order, b->sorted_slot, visible, 32);\n", ""),
    (R, "        rank_kernel<<<blocks(visible), kThreads>>>(visible, b->sorted_depth.data, b->sorted_slot.data, b->id.data, b->index.data, b->tiles.data,\n                                                   b->ranked_slot.data, b->sorted_tiles.data);\n        entries = scan(b->sorted_tiles,", "        entries = scan(b->tiles,"),
    (R, "b->ranked_slot.data, b->outline.data, b->sorted_tiles.data, b->offset.data,\n                                                   b->tile_key.data, b->entry.data);", "b->order.data, b->outline.data, b->tiles.data, b->offset.data,\n                                                   b->tile_key.data, b->entry.data, b->depth.data);"),
    (R, "for (auto *k : {&b->tile_key, &b->sorted_tile, &b->entry, &b->sorted_entry}) k->reserve(entries);", "for (auto *k : {&b->tile_key, &b->sorted_tile}) k->reserve(entries);\n    for (auto *k : {&b->entry, &b->sorted_entry}) k->reserve(entries);"),
    (R, "entries, 32 - __builtin_clz(grid));", "entries, 64 - __builtin_clz(grid));")])
make("no4_morton", [(M, "        sort_by_position(scene);\n", "")])
make("no5_balance", [(R, "kFewRows = 4;", "kFewRows = 1 << 20;")])
make("no6_data", [
    (R, "!certainly_outside(v, p) && project", "project"),
    (R, "    __half v[48];", "    float v[48];"),
    (R, "__half2float(half.v[3 * k]), __half2float(half.v[3 * k + 1]), __half2float(half.v[3 * k + 2])", "half.v[3 * k], half.v[3 * k + 1], half.v[3 * k + 2]"),
    (R, "__float2half((&s.sh[16L * i].x)[k])", "(&s.sh[16L * i].x)[k]"),
    (R, """                    float alpha = fminf(0.99f, exp2f(s.peak + exponent));
                    alpha = exponent > 0 || alpha < 1.0f / 255.0f ? 0 : alpha;
                    done[k] |= through[k] * (1 - alpha) < kOpaque;
                    float weight = done[k] ? 0 : alpha * through[k];
""", """                    float alpha = fminf(0.99f, s.peak * expf(exponent));
                    if (done[k] || exponent > 0 || alpha < 1.0f / 255.0f) continue;
                    if (through[k] * (1 - alpha) < kOpaque) {
                        done[k] = true;
                        continue;
                    }
                    float weight = alpha * through[k];
"""),
    (R, "kLog2e = 1.442695f", "kLog2e = 1"), (R, "log2f(opacity[i])", "opacity[i]")])
for rows in (1, 2, 4, 8, 16, 32): make(f"rows_{rows}", [(R, "kFewRows = 4;", f"kFewRows = {rows};")])
