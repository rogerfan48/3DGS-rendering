#include "renderer.h"
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "splat.cuh"

const char *const kStageNames[STAGES] = {"cull", "setup", "depth sort", "emit", "tile sort", "blend"};

#define CHECK(call)                                                                                  \
    do {                                                                                             \
        cudaError_t status_ = (call);                                                                \
        if (status_ != cudaSuccess) {                                                                \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)), exit(1); \
        }                                                                                            \
    } while (0)

template <class T> struct Buffer {
    T *data = nullptr;
    size_t size = 0;
    void reserve(size_t n) {
        if (n <= size) return;
        CHECK(cudaFree(data));
        size = n;
        CHECK(cudaMalloc(&data, n * sizeof(T)));
    }
    void upload(const T *host, size_t n) {
        reserve(n);
        CHECK(cudaMemcpy(data, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(data); }
};

// What blending needs of a splat, in 32 bytes. Its opacity at (dx, dy) is 2^(peak + a dx^2 + b dx dy + c dy^2);
// the colour is stored as 3 x 21 bits in steps of 2^-16.
struct alignas(16) Paint {
    float x, y, a, b, c, peak;
    uint32_t color[2];
};

__device__ __forceinline__ void pack_color(float3 c, uint32_t *out) {
    auto fixed = [](float v) { return (uint64_t)min((uint32_t)(v * 65536 + 0.5f), (1u << 21) - 1); };
    uint64_t bits = fixed(c.x) | fixed(c.y) << 21 | fixed(c.z) << 42;
    out[0] = bits, out[1] = bits >> 32;
}

__device__ __forceinline__ float3 unpack_color(const uint32_t *in) {
    uint64_t bits = (uint64_t)in[1] << 32 | in[0];
    auto real = [](uint32_t v) { return (v & ((1u << 21) - 1)) * (1 / 65536.f); };
    return {real(bits), real(bits >> 21), real(bits >> 42)};
}

// Spherical harmonics of one Gaussian in half precision, 96 instead of 192 bytes.
struct alignas(16) HalfSh {
    __half v[48];
};

struct Renderer::Buffers {
    int n;
    Buffer<float4> position;  // and an upper bound of the standard deviation
    Buffer<HalfSh> sh;
    Buffer<float> covariance, opacity;
    Buffer<uint32_t> index;  // place in the scene file
    // per Gaussian: is it visible, and how many visible ones come before it (its slot)
    Buffer<int> visible, slot;
    // per visible splat, by slot
    Buffer<uint32_t> id, order, depth;
    Buffer<Paint> paint;
    Buffer<Outline> outline;
    Buffer<int> tiles;
    // per visible splat, by rank in depth
    Buffer<uint32_t> sorted_depth, sorted_slot, ranked_slot;
    Buffer<int> sorted_tiles, offset;
    // per (tile, splat) pair
    Buffer<uint32_t> tile_key, sorted_tile, entry, sorted_entry;
    // per tile
    Buffer<int2> range;
    Buffer<char> scratch;
    cudaEvent_t mark[STAGES + 1];
};

__device__ __forceinline__ float3 xyz(float4 p) { return {p.x, p.y, p.z}; }

__global__ void cull_kernel(int n, View v, const float4 *position, const float *covariance, const float *opacity, int *visible) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Splat s;
    Outline o;
    float4 p = position[i];
    visible[i] = !certainly_outside(v, p) && project(v, xyz(p), covariance + 6 * i, s, opacity[i], &o);
}

__global__ void compact_kernel(int n, const int *visible, const int *slot, uint32_t *id) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && visible[i]) id[slot[i]] = i;
}

// Most splats reach a few tile rows, some a hundred. A thread walks up to kFewRows rows itself; a taller splat is
// shared by the 32 threads of its warp, one row each. Calls visit(outline, row, owner) for every row.
static const int kFewRows = 4;

template <class T> __device__ __forceinline__ T broadcast(T value, int lane) {
    uint32_t *w = (uint32_t *)&value;
    for (int k = 0; k < (int)(sizeof(T) / 4); k++) w[k] = __shfl_sync(~0u, w[k], lane);
    return value;
}

__device__ __forceinline__ int warp_sum(int v) {
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(~0u, v, d);
    return v;
}

// Sum over the lanes before this one.
__device__ __forceinline__ int warp_scan(int v, int lane) {
    int total = v;
    for (int d = 1; d < 32; d *= 2) {
        int before = __shfl_up_sync(~0u, total, d);
        if (lane >= d) total += before;
    }
    return total - v;
}

__device__ int count_tiles(const Outline &own, bool valid, int lane) {
    int rows = valid ? own.rect.y1 - own.rect.y0 : 0, count = 0;
    RowSpan r;
    if (rows <= kFewRows)
        for (int k = 0; k < rows; k++)
            if (row_span(own, own.rect.y0 + k, r)) count += r.x1 - r.x0;
    for (uint32_t tall = __ballot_sync(~0u, rows > kFewRows); tall; tall &= tall - 1) {
        int owner = __ffs(tall) - 1, part = 0;
        Outline o = broadcast(own, owner);
        for (int row = o.rect.y0 + lane; row < o.rect.y1; row += 32)
            if (row_span(o, row, r)) part += r.x1 - r.x0;
        part = warp_sum(part);
        if (lane == owner) count = part;
    }
    return count;
}

// Shape, colour, depth and number of tiles of every visible splat.
__global__ void setup_kernel(int n, View v, const uint32_t *id, const float4 *position, const float *covariance, const float *opacity, const HalfSh *sh,
                             Paint *paint, Outline *outline, int *tiles, uint32_t *depth, uint32_t *order) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = slot < n;
    Splat s;
    Outline o;
    if (valid) {
        uint32_t i = id[slot];
        float3 at = xyz(position[i]);
        project(v, at, covariance + 6 * i, s, opacity[i], &o);
        const float kLog2e = 1.442695f;
        Paint p = {s.x, s.y, -0.5f * kLog2e * s.a, -kLog2e * s.b, -0.5f * kLog2e * s.c, log2f(opacity[i])};
        HalfSh half = sh[i];
        float3 c[16];
        for (int k = 0; k < 16; k++) c[k] = {__half2float(half.v[3 * k]), __half2float(half.v[3 * k + 1]), __half2float(half.v[3 * k + 2])};
        pack_color(sh_color(c, view_direction(v, at)), p.color);
        paint[slot] = p, outline[slot] = o, depth[slot] = __float_as_uint(s.depth), order[slot] = slot;
    }
    int count = count_tiles(o, valid, threadIdx.x % 32);
    if (valid) tiles[slot] = count;
}

// Moves each splat to its final rank: splats of equal depth, rarely more than two, follow their order in the scene file.
__global__ void rank_kernel(int n, const uint32_t *sorted_depth, const uint32_t *sorted_slot, const uint32_t *id, const uint32_t *index,
                            const int *tiles, uint32_t *ranked_slot, int *sorted_tiles) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    uint32_t slot = sorted_slot[at], depth = sorted_depth[at];
    int rank = at;
    auto place = [&](int k) { return index[id[sorted_slot[k]]]; };
    for (int k = at - 1; k >= 0 && sorted_depth[k] == depth; k--) rank -= place(k) > place(at);
    for (int k = at + 1; k < n && sorted_depth[k] == depth; k++) rank += place(k) < place(at);
    ranked_slot[rank] = slot, sorted_tiles[rank] = tiles[slot];
}

static const int kSlotBits = 28;  // an entry is a splat's slot and, above it, the mask of the blocks it reaches

__device__ __forceinline__ void emit_row(const RowSpan &r, int row, int grid_x, uint32_t slot, int out, uint32_t *tile, uint32_t *entry) {
    for (int x = r.x0; x < r.x1; x++, out++) tile[out] = row * grid_x + x, entry[out] = r.blocks(x) << kSlotBits | slot;
}

// One tile -> splat pair for every tile a splat reaches, in order of depth.
__global__ void emit_kernel(int n, int grid_x, const uint32_t *ranked_slot, const Outline *outline, const int *sorted_tiles, const int *offset,
                            uint32_t *tile, uint32_t *entry) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32, rows = 0, out = 0;
    uint32_t slot = 0;
    Outline own;
    RowSpan r;
    if (rank < n && sorted_tiles[rank]) slot = ranked_slot[rank], out = offset[rank], own = outline[slot], rows = own.rect.y1 - own.rect.y0;
    if (rows <= kFewRows)
        for (int k = 0; k < rows; k++) {
            if (!row_span(own, own.rect.y0 + k, r)) continue;
            emit_row(r, own.rect.y0 + k, grid_x, slot, out, tile, entry);
            out += r.x1 - r.x0;
        }
    for (uint32_t tall = __ballot_sync(~0u, rows > kFewRows); tall; tall &= tall - 1) {
        int owner = __ffs(tall) - 1;
        Outline o = broadcast(own, owner);
        uint32_t its_slot = __shfl_sync(~0u, slot, owner);
        int its_out = __shfl_sync(~0u, out, owner);
        for (int first = o.rect.y0; first < o.rect.y1; first += 32) {
            int row = first + lane;
            bool hit = row < o.rect.y1 && row_span(o, row, r);
            int count = hit ? r.x1 - r.x0 : 0, before = warp_scan(count, lane);
            if (hit) emit_row(r, row, grid_x, its_slot, its_out + before, tile, entry);
            its_out += __shfl_sync(~0u, before + count, 31);
        }
    }
}

// First and last entry of each tile in the sorted list.
__global__ void ranges_kernel(int entries, const uint32_t *tile, int2 *range) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    if (i == 0 || tile[i] != tile[i - 1]) range[tile[i]].x = i;
    if (i == entries - 1 || tile[i] != tile[i + 1]) range[tile[i]].y = i + 1;
}

// One block of threads per tile, one warp per 8x8 pixel block, two pixels per thread: blends front to back.
__global__ void __launch_bounds__(128) blend_kernel(int width, int height, int grid_x, const int2 *range, const uint32_t *entry,
                                                    const Paint *paint, float *image) {
    const int kBatch = 128, kPixels = 2;
    __shared__ Paint batch[kBatch];
    __shared__ float4 batch_color[kBatch];
    __shared__ uint32_t batch_mask[4][kBatch / 32];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int px = blockIdx.x * kTile + warp % 2 * kBlock + lane % kBlock, py = blockIdx.y * kTile + warp / 2 * kBlock + lane / kBlock * kPixels;
    int2 r = range[blockIdx.y * grid_x + blockIdx.x];
    float through[kPixels];
    float3 sum[kPixels];
    bool done[kPixels];
    for (int k = 0; k < kPixels; k++) through[k] = 1, sum[k] = {0, 0, 0}, done[k] = px >= width || py + k >= height;

    bool finished = false;
    for (int first = r.x; first < r.y; first += kBatch) {
        if (__syncthreads_and(finished)) break;
        uint32_t blocks = 0;
        if (first + t < r.y) {
            uint32_t e = entry[first + t];
            blocks = e >> kSlotBits;
            Paint p = paint[e & ((1u << kSlotBits) - 1)];
            float3 color = unpack_color(p.color);
            batch[t] = p, batch_color[t] = {color.x, color.y, color.z, 0};
        }
        for (int b = 0; b < 4; b++) {
            uint32_t bits = __ballot_sync(~0u, blocks >> b & 1);
            if (lane == 0) batch_mask[b][warp] = bits;
        }
        __syncthreads();
        for (int word = 0; word < kBatch / 32 && !finished; word++) {
            for (uint32_t bits = batch_mask[warp][word]; bits; bits &= bits - 1) {
                int j = word * 32 + __ffs(bits) - 1;
                Paint s = batch[j];
                float4 color = batch_color[j];
                float dx = s.x - px, fixed = s.a * dx * dx, slope = s.b * dx;
                for (int k = 0; k < kPixels; k++) {
                    float dy = s.y - (py + k), exponent = fixed + dy * (slope + s.c * dy);
                    float alpha = fminf(0.99f, exp2f(s.peak + exponent));
                    alpha = exponent > 0 || alpha < 1.0f / 255.0f ? 0 : alpha;
                    done[k] |= through[k] * (1 - alpha) < kOpaque;
                    float weight = done[k] ? 0 : alpha * through[k];
                    sum[k].x += weight * color.x, sum[k].y += weight * color.y, sum[k].z += weight * color.z;
                    through[k] -= weight;
                }
            }
            finished = __all_sync(~0u, done[0] && done[1]);
        }
    }
    size_t plane = (size_t)width * height;
    for (int k = 0; k < kPixels; k++) {
        if (px >= width || py + k >= height) continue;
        size_t at = (size_t)(py + k) * width + px;
        image[at] = sum[k].x, image[at + plane] = sum[k].y, image[at + 2 * plane] = sum[k].z;
    }
}

Renderer::Renderer(const Scene &s) : b(new Buffers) {
    b->n = s.n;
    std::vector<float4> position(s.n);
    for (int i = 0; i < s.n; i++) {
        const float *c = &s.covariance[6L * i];  // the largest eigenvalue is at most the largest absolute row sum
        float bound = fmaxf(c[0] + fabsf(c[1]) + fabsf(c[2]), fmaxf(fabsf(c[1]) + c[3] + fabsf(c[4]), fabsf(c[2]) + fabsf(c[4]) + c[5]));
        position[i] = {s.position[i].x, s.position[i].y, s.position[i].z, sqrtf(bound)};
    }
    b->position.upload(position.data(), s.n);
    std::vector<HalfSh> sh(s.n);
#pragma omp parallel for
    for (int i = 0; i < s.n; i++)
        for (int k = 0; k < 48; k++) sh[i].v[k] = __float2half((&s.sh[16L * i].x)[k]);
    b->sh.upload(sh.data(), s.n);
    b->covariance.upload(s.covariance.data(), s.covariance.size());
    b->opacity.upload(s.opacity.data(), s.n);
    std::vector<uint32_t> index = s.index;
    if (index.empty()) index.resize(s.n), std::iota(index.begin(), index.end(), 0);
    b->index.upload(index.data(), s.n);
    for (auto *k : {&b->id, &b->order, &b->depth, &b->sorted_depth, &b->sorted_slot, &b->ranked_slot}) k->reserve(s.n);
    for (auto *k : {&b->visible, &b->slot, &b->tiles, &b->sorted_tiles, &b->offset}) k->reserve(s.n + 1);
    b->paint.reserve(s.n), b->outline.reserve(s.n);
    for (auto &e : b->mark) CHECK(cudaEventCreate(&e));
}

Renderer::~Renderer() {
    for (auto &e : b->mark) cudaEventDestroy(e);
    delete b;
}

void Renderer::render(const View &v, float *image, FrameStats *stats) {
    const int kThreads = 256;
    auto blocks = [](long n) { return (unsigned)((n + kThreads - 1) / kThreads); };
    auto mark = [&](int i) { if (stats) CHECK(cudaEventRecord(b->mark[i])); };
    // out[i] = in[0] + ... + in[i - 1]; returns the sum of all n, which ends up in out[n].
    auto scan = [&](const Buffer<int> &in, Buffer<int> &out, int n) {
        size_t need = 0;
        n++;
        cub::DeviceScan::ExclusiveSum(nullptr, need, in.data, out.data, n);
        b->scratch.reserve(need);
        CHECK(cub::DeviceScan::ExclusiveSum(b->scratch.data, need, in.data, out.data, n));
        int sum;
        CHECK(cudaMemcpy(&sum, out.data + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
        return sum;
    };
    auto sort = [&](const Buffer<uint32_t> &key, Buffer<uint32_t> &key_out, const Buffer<uint32_t> &value, Buffer<uint32_t> &value_out, int n, int bits) {
        size_t need = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, need, key.data, key_out.data, value.data, value_out.data, n, 0, bits);
        b->scratch.reserve(need);
        CHECK(cub::DeviceRadixSort::SortPairs(b->scratch.data, need, key.data, key_out.data, value.data, value_out.data, n, 0, bits));
    };
    int grid_x = (v.width + kTile - 1) / kTile, grid_y = (v.height + kTile - 1) / kTile, grid = grid_x * grid_y, entries = 0;

    mark(CULL);
    cull_kernel<<<blocks(b->n), kThreads>>>(b->n, v, b->position.data, b->covariance.data, b->opacity.data, b->visible.data);
    int visible = scan(b->visible, b->slot, b->n);
    if (visible) compact_kernel<<<blocks(b->n), kThreads>>>(b->n, b->visible.data, b->slot.data, b->id.data);
    mark(SETUP);
    if (visible)
        setup_kernel<<<blocks(visible), kThreads>>>(visible, v, b->id.data, b->position.data, b->covariance.data, b->opacity.data, b->sh.data,
                                                    b->paint.data, b->outline.data, b->tiles.data, b->depth.data, b->order.data);
    mark(DEPTH_SORT);
    if (visible) sort(b->depth, b->sorted_depth, b->order, b->sorted_slot, visible, 32);
    mark(EMIT);
    if (visible) {
        rank_kernel<<<blocks(visible), kThreads>>>(visible, b->sorted_depth.data, b->sorted_slot.data, b->id.data, b->index.data, b->tiles.data,
                                                   b->ranked_slot.data, b->sorted_tiles.data);
        entries = scan(b->sorted_tiles, b->offset, visible);
    }
    for (auto *k : {&b->tile_key, &b->sorted_tile, &b->entry, &b->sorted_entry}) k->reserve(entries);
    b->range.reserve(grid);
    if (entries)
        emit_kernel<<<blocks(visible), kThreads>>>(visible, grid_x, b->ranked_slot.data, b->outline.data, b->sorted_tiles.data, b->offset.data,
                                                   b->tile_key.data, b->entry.data);
    mark(TILE_SORT);
    CHECK(cudaMemsetAsync(b->range.data, 0, grid * sizeof(int2)));
    if (entries) {
        sort(b->tile_key, b->sorted_tile, b->entry, b->sorted_entry, entries, 32 - __builtin_clz(grid));
        ranges_kernel<<<blocks(entries), kThreads>>>(entries, b->sorted_tile.data, b->range.data);
    }
    mark(BLEND);
    blend_kernel<<<dim3(grid_x, grid_y), 128>>>(v.width, v.height, grid_x, b->range.data, b->sorted_entry.data, b->paint.data, image);
    mark(STAGES);
    CHECK(cudaGetLastError());
    if (stats) {
        CHECK(cudaEventSynchronize(b->mark[STAGES]));
        for (int i = 0; i < STAGES; i++) {
            float ms;
            CHECK(cudaEventElapsedTime(&ms, b->mark[i], b->mark[i + 1]));
            stats->stage_ms[i] = ms;
        }
        stats->entries = entries;
    }
}
