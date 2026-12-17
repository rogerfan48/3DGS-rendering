#include "renderer.h"
#include <cstdio>
#include <cstdlib>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include "splat.cuh"

const char *const kStageNames[STAGES] = {"project", "scan", "emit", "sort", "ranges", "blend"};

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

struct Renderer::Buffers {
    int n;
    Buffer<float3> position, sh;
    Buffer<float> covariance, opacity;
    // per Gaussian, for the current view
    Buffer<Splat> splat;
    Buffer<Outline> outline;
    Buffer<float3> color;
    Buffer<int> tiles, offset;
    // per (tile, Gaussian) pair
    Buffer<uint64_t> key, sorted_key;
    Buffer<uint32_t> id, sorted_id;
    // per tile
    Buffer<int2> range;
    Buffer<char> scratch;
    cudaEvent_t mark[STAGES + 1];
};

// Projects each Gaussian, computes its colour and counts the tiles it touches.
__global__ void project_kernel(int n, View v, const float3 *position, const float *covariance, const float *opacity, const float3 *sh,
                               Splat *splat, Outline *outline, float3 *color, int *tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Splat s;
    tiles[i] = 0;
    Outline o;
    if (!project(v, position[i], covariance + 6 * i, s, opacity[i], &o)) return;
    int count = 0;
    RowSpan r;
    for (int row = o.rect.y0; row < o.rect.y1; row++)
        if (row_span(o, row, r)) count += r.x1 - r.x0;
    if (count == 0) return;
    splat[i] = s, outline[i] = o;
    color[i] = sh_color(sh + 16 * i, view_direction(v, position[i]));
    tiles[i] = count;
}

static const int kIdBits = 28;  // an entry is a splat id and, above it, the mask of the blocks it reaches

// One (tile, depth) -> Gaussian pair for every tile a Gaussian touches.
__global__ void emit_kernel(int n, int grid_x, const Splat *splat, const Outline *outline, const int *tiles, const int *offset, uint64_t *key, uint32_t *id) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || tiles[i] == 0) return;
    Outline o = outline[i];
    uint32_t depth = __float_as_uint(splat[i].depth);
    int out = offset[i];
    RowSpan r;
    for (int row = o.rect.y0; row < o.rect.y1; row++) {
        if (!row_span(o, row, r)) continue;
        for (int x = r.x0; x < r.x1; x++, out++) key[out] = (uint64_t)(row * grid_x + x) << 32 | depth, id[out] = r.blocks(x) << kIdBits | i;
    }
}

// First and last entry of each tile in the sorted list.
__global__ void ranges_kernel(int entries, const uint64_t *key, int2 *range) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    uint32_t tile = key[i] >> 32;
    if (i == 0 || tile != key[i - 1] >> 32) range[tile].x = i;
    if (i == entries - 1 || tile != key[i + 1] >> 32) range[tile].y = i + 1;
}

// One block of threads per tile, one warp per 8x8 pixel block, two pixels per thread: blends front to back.
__global__ void __launch_bounds__(128) blend_kernel(int width, int height, int grid_x, const int2 *range, const uint32_t *entry,
                                                    const Splat *splat, const float *opacity, const float3 *color, float *image) {
    const int kBatch = 128, kPixels = 2;
    __shared__ Splat batch_splat[kBatch];
    __shared__ float batch_opacity[kBatch];
    __shared__ float3 batch_color[kBatch];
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
            uint32_t e = entry[first + t], i = e & ((1u << kIdBits) - 1);
            blocks = e >> kIdBits;
            batch_splat[t] = splat[i], batch_opacity[t] = opacity[i], batch_color[t] = color[i];
        }
        for (int b = 0; b < 4; b++) {
            uint32_t bits = __ballot_sync(~0u, blocks >> b & 1);
            if (lane == 0) batch_mask[b][warp] = bits;
        }
        __syncthreads();
        for (int word = 0; word < kBatch / 32 && !finished; word++) {
            for (uint32_t bits = batch_mask[warp][word]; bits; bits &= bits - 1) {
                int j = word * 32 + __ffs(bits) - 1;
                const Splat &s = batch_splat[j];
                float dx = s.x - px;
                for (int k = 0; k < kPixels; k++) {
                    float alpha = coverage(dx, s.y - (py + k), s.a, s.b, s.c, batch_opacity[j]);
                    if (done[k] || alpha == 0) continue;
                    float next = through[k] * (1 - alpha), weight = alpha * through[k];
                    if (next < kOpaque) {
                        done[k] = true;
                        continue;
                    }
                    sum[k].x += weight * batch_color[j].x, sum[k].y += weight * batch_color[j].y, sum[k].z += weight * batch_color[j].z;
                    through[k] = next;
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
    b->position.upload(s.position.data(), s.n);
    b->sh.upload(s.sh.data(), s.sh.size());
    b->covariance.upload(s.covariance.data(), s.covariance.size());
    b->opacity.upload(s.opacity.data(), s.n);
    b->splat.reserve(s.n), b->outline.reserve(s.n), b->color.reserve(s.n), b->tiles.reserve(s.n), b->offset.reserve(s.n);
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
    int n = b->n, grid_x = (v.width + kTile - 1) / kTile, grid_y = (v.height + kTile - 1) / kTile, grid = grid_x * grid_y;
    size_t need = 0;

    mark(PROJECT);
    project_kernel<<<blocks(n), kThreads>>>(n, v, b->position.data, b->covariance.data, b->opacity.data, b->sh.data,
                                            b->splat.data, b->outline.data, b->color.data, b->tiles.data);
    mark(SCAN);
    cub::DeviceScan::ExclusiveSum(nullptr, need, b->tiles.data, b->offset.data, n);
    b->scratch.reserve(need);
    CHECK(cub::DeviceScan::ExclusiveSum(b->scratch.data, need, b->tiles.data, b->offset.data, n));
    int last_offset, last_tiles;
    CHECK(cudaMemcpy(&last_offset, b->offset.data + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&last_tiles, b->tiles.data + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    int entries = last_offset + last_tiles;
    for (auto *k : {&b->key, &b->sorted_key}) k->reserve(entries);
    for (auto *k : {&b->id, &b->sorted_id}) k->reserve(entries);
    b->range.reserve(grid);

    mark(EMIT);
    emit_kernel<<<blocks(n), kThreads>>>(n, grid_x, b->splat.data, b->outline.data, b->tiles.data, b->offset.data, b->key.data, b->id.data);
    mark(SORT);
    int bits = 32 + 32 - __builtin_clz(grid);
    cub::DeviceRadixSort::SortPairs(nullptr, need, b->key.data, b->sorted_key.data, b->id.data, b->sorted_id.data, entries, 0, bits);
    b->scratch.reserve(need);
    CHECK(cub::DeviceRadixSort::SortPairs(b->scratch.data, need, b->key.data, b->sorted_key.data, b->id.data, b->sorted_id.data, entries, 0, bits));
    mark(RANGES);
    CHECK(cudaMemsetAsync(b->range.data, 0, grid * sizeof(int2)));
    if (entries) ranges_kernel<<<blocks(entries), kThreads>>>(entries, b->sorted_key.data, b->range.data);
    mark(BLEND);
    blend_kernel<<<dim3(grid_x, grid_y), 128>>>(v.width, v.height, grid_x, b->range.data, b->sorted_id.data, b->splat.data,
                                                b->opacity.data, b->color.data, image);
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
