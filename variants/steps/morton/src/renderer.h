#pragma once
#include <vector>
#include "scene.h"

enum Stage { CULL, DEPTH_SORT, SETUP, EMIT, TILE_SORT, BLEND, STAGES };
extern const char *const kStageNames[STAGES];

struct FrameStats {
    double stage_ms[STAGES] = {};
    long entries = 0;  // (tile, Gaussian) pairs
};

// Renders a scene on one GPU. Images are planar float RGB (3 x height x width) in device memory.
class Renderer {
public:
    explicit Renderer(const Scene &scene);
    ~Renderer();
    void render(const View &view, float *image, FrameStats *stats = nullptr);
    struct Buffers;

private:
    Buffers *b;
};

// The same image computed on the CPU, straight from the definition.
void render_cpu(const Scene &scene, const View &view, float *image);
