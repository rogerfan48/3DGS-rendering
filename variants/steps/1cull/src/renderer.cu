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
    int count = 0, x0, x1;
    for (int row = o.rect.y0; row < o.rect.y1; row++)
        if (tile_span(o, row, x0, x1)) count += x1 - x0;
    if (count == 0) return;
    splat[i] = s, outline[i] = o;
    color[i] = sh_color(sh + 16 * i, view_direction(v, position[i]));
    tiles[i] = count;
}

// One (tile, depth) -> Gaussian pair for every tile a Gaussian touches.
__global__ void emit_kernel(int n, int grid_x, const Splat *splat, const Outline *outline, const int *tiles, const int *offset, uint64_t *key, uint32_t *id) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || tiles[i] == 0) return;
    Outline o = outline[i];
    uint32_t depth = __float_as_uint(splat[i].depth);
    int out = offset[i], x0, x1;
    for (int row = o.rect.y0; row < o.rect.y1; row++) {
        if (!tile_span(o, row, x0, x1)) continue;
        for (int x = x0; x < x1; x++, out++) key[out] = (uint64_t)(row * grid_x + x) << 32 | depth, id[out] = i;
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

// One block per tile, one thread per pixel: blends the tile's splats front to back.
__global__ void __launch_bounds__(kTile *kTile) blend_kernel(int width, int height, int grid_x, const int2 *range, const uint32_t *id,
                                                            const Splat *splat, const float *opacity, const float3 *color, float *image) {
    const int kBatch = kTile * kTile;
    __shared__ Splat batch_splat[kBatch];
    __shared__ float batch_opacity[kBatch];
    __shared__ float3 batch_color[kBatch];
    int px = blockIdx.x * kTile + threadIdx.x, py = blockIdx.y * kTile + threadIdx.y, t = threadIdx.y * kTile + threadIdx.x;
    bool inside = px < width && py < height, done = !inside;
    int2 r = range[blockIdx.y * grid_x + blockIdx.x];
    float through = 1;
    float3 sum = {0, 0, 0};

    for (int first = r.x; first < r.y; first += kBatch) {
        if (__syncthreads_and(done)) break;
        if (first + t < r.y) {
            uint32_t i = id[first + t];
            batch_splat[t] = splat[i], batch_opacity[t] = opacity[i], batch_color[t] = color[i];
        }
        __syncthreads();
        int count = min(kBatch, r.y - first);
        for (int j = 0; j < count && !done; j++) {
            const Splat &s = batch_splat[j];
            float alpha = coverage(s.x - px, s.y - py, s.a, s.b, s.c, batch_opacity[j]);
            if (alpha == 0) continue;
            float next = through * (1 - alpha);
            if (next < kOpaque) {
                done = true;
                break;
            }
            float weight = alpha * through;
            sum.x += weight * batch_color[j].x, sum.y += weight * batch_color[j].y, sum.z += weight * batch_color[j].z;
            through = next;
        }
    }
    if (!inside) return;
    size_t at = (size_t)py * width + px, plane = (size_t)width * height;
    image[at] = sum.x, image[at + plane] = sum.y, image[at + 2 * plane] = sum.z;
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
    blend_kernel<<<dim3(grid_x, grid_y), dim3(kTile, kTile)>>>(v.width, v.height, grid_x, b->range.data, b->sorted_id.data,
                                                               b->splat.data, b->opacity.data, b->color.data, image);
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
