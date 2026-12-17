#include <algorithm>
#include <numeric>
#include "renderer.h"
#include "splat.cuh"

void render_cpu(const Scene &scene, const View &v, float *image) {
    int grid_x = (v.width + kTile - 1) / kTile, grid_y = (v.height + kTile - 1) / kTile;
    std::vector<Splat> splat(scene.n);
    std::vector<float3> color(scene.n);
    std::vector<char> visible(scene.n);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < scene.n; i++) {
        visible[i] = project(v, scene.position[i], &scene.covariance[6L * i], splat[i]) && tiles_of(splat[i], grid_x, grid_y).count() > 0;
        if (visible[i]) color[i] = sh_color(&scene.sh[16L * i], view_direction(v, scene.position[i]));
    }
    std::vector<int> order(scene.n);
    std::iota(order.begin(), order.end(), 0);
    order.erase(std::remove_if(order.begin(), order.end(), [&](int i) { return !visible[i]; }), order.end());
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return splat[i].depth < splat[j].depth; });
    std::vector<std::vector<int>> list(grid_x * grid_y);
    for (int i : order) {
        TileRect r = tiles_of(splat[i], grid_x, grid_y);
        for (int y = r.y0; y < r.y1; y++)
            for (int x = r.x0; x < r.x1; x++) list[y * grid_x + x].push_back(i);
    }

    size_t plane = (size_t)v.width * v.height;
#pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < v.height; y++)
        for (int x = 0; x < v.width; x++) {
            float through = 1;
            float3 sum = {0, 0, 0};
            for (int i : list[y / kTile * grid_x + x / kTile]) {
                const Splat &s = splat[i];
                float alpha = coverage(s.x - x, s.y - y, s.a, s.b, s.c, scene.opacity[i]);
                if (alpha == 0) continue;
                if (through * (1 - alpha) < kOpaque) break;
                float weight = alpha * through;
                sum.x += weight * color[i].x, sum.y += weight * color[i].y, sum.z += weight * color[i].z;
                through *= 1 - alpha;
            }
            size_t at = (size_t)y * v.width + x;
            image[at] = sum.x, image[at + plane] = sum.y, image[at + 2 * plane] = sum.z;
        }
}
