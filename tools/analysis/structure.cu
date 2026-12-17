// CPU analysis of one view: which part of the basic pipeline's work reaches the image.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <string>
#include "scene.h"
#include "splat.cuh"

int main(int argc, char **argv) {
    std::string res = argv[1];
    for (int a = 2; a < argc; a++) {
        std::string path = argv[a], name = path.substr(path.find_last_of('/') + 1);
        Scene sc = load_scene(path + "/point_cloud.ply");
        auto cams = test_split(load_cameras(path + "/cameras.json"));
        Camera cam = cams[cams.size() / 2];
        double f = std::min(1.0, 1600.0 / cam.width);
        for (auto n : {"bicycle", "flowers", "garden", "stump", "treehill"}) if (name == n) f = 0.25;
        for (auto n : {"bonsai", "counter", "kitchen", "room"}) if (name == n) f = 0.5;
        if (res == "4k") f = 3840.0 / cam.width;
        View v = make_view(cam, cam.width * f + 0.5, cam.height * f + 0.5);
        int gx = (v.width + 15) / 16, gy = (v.height + 15) / 16;
        std::vector<Splat> sp(sc.n);
        std::vector<char> vis(sc.n);
        std::vector<TileRect> rect(sc.n);
        long front = 0;
#pragma omp parallel for reduction(+ : front)
        for (int i = 0; i < sc.n; i++) {
            bool ok = project(v, sc.position[i], &sc.covariance[6L * i], sp[i]);
            front += ok;
            if (ok) rect[i] = tiles_of(sp[i], gx, gy), ok = rect[i].count() > 0;
            vis[i] = ok;
        }
        std::vector<int> order;
        for (int i = 0; i < sc.n; i++) if (vis[i]) order.push_back(i);
        long nv = order.size(), hist[6] = {}, histw[6] = {};
        for (int i : order) {
            int c = rect[i].count(), b = c == 1 ? 0 : c <= 4 ? 1 : c <= 16 ? 2 : c <= 64 ? 3 : c <= 256 ? 4 : 5;
            hist[b]++, histw[b] += c;
        }
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return sp[i].depth < sp[j].depth; });
        std::vector<std::vector<int>> list(gx * gy);
        for (int i : order)
            for (int y = rect[i].y0; y < rect[i].y1; y++)
                for (int x = rect[i].x0; x < rect[i].x1; x++) list[y * gx + x].push_back(i);
        std::vector<char> useful(sc.n);
        long L = 0, read = 0, read8 = 0, e16 = 0, e8 = 0, e4 = 0, live16 = 0, live8 = 0, tests = 0, used = 0, fin = 0, longest = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : L, read, read8, e16, e8, e4, live16, live8, tests, used, fin) reduction(max : longest)
        for (int t = 0; t < gx * gy; t++) {
            float T[256];
            bool done[256];
            for (int p = 0; p < 256; p++) T[p] = 1, done[p] = t % gx * 16 + p % 16 >= v.width || t / gx * 16 + p / 16 >= v.height;
            auto &l = list[t];
            L += l.size(), longest = std::max(longest, (long)l.size());
            bool tile_done = false;
            for (int i : l) {
                int alive8[4] = {}, alive = 0;
                for (int p = 0; p < 256; p++) alive += !done[p], alive8[p / 128 * 2 + p % 16 / 8] += !done[p];
                if (!alive) tile_done = true;
                read += !tile_done;
                for (int q = 0; q < 4; q++) read8 += alive8[q] > 0;
                unsigned hit4 = 0, lh8 = 0;
                bool lh = false;
                for (int p = 0; p < 256; p++) {
                    int x = t % gx * 16 + p % 16, y = t / gx * 16 + p / 16;
                    float al = coverage(sp[i].x - x, sp[i].y - y, sp[i].a, sp[i].b, sp[i].c, sc.opacity[i]);
                    tests += !done[p];
                    if (al == 0) continue;
                    hit4 |= 1u << (p / 64 * 4 + p % 16 / 4);
                    if (done[p]) continue;
                    used++, lh = true, lh8 |= 1u << (p / 128 * 2 + p % 16 / 8);
                    if (T[p] * (1 - al) < kOpaque) done[p] = true;
                    else T[p] *= 1 - al;
                }
                e16 += hit4 != 0, e4 += __builtin_popcount(hit4);
                for (int q = 0; q < 4; q++) { unsigned m = 0x33u << (q / 2 * 8 + q % 2 * 2); e8 += (hit4 & m) != 0; }
                live16 += lh, live8 += __builtin_popcount(lh8);
                if (lh) useful[i] = 1;
            }
            bool all = true;
            for (int p = 0; p < 256; p++) all &= done[p];
            fin += all;
        }
        long nu = std::accumulate(useful.begin(), useful.end(), 0L);
        double T = gx * gy;
        printf("%s %s %dx%d: N %.2fM, in front %.2fM, visible %.2fM, with an effect on the image %.2fM\n", name.c_str(), res.c_str(), v.width, v.height, sc.n / 1e6, front / 1e6, nv / 1e6, nu / 1e6);
        printf("  entries %.2fM (%.1f per visible), list mean %.0f max %ld; splats with 1/2-4/5-16/17-64/65-256/more tiles: %% ", L / 1e6, (double)L / nv, L / T, longest);
        for (long h : hist) printf("%.1f ", 100. * h / nv);
        printf(" %% of entries ");
        for (long h : histw) printf("%.1f ", 100. * h / L);
        printf("\n  tiles finishing early %.0f %%; entries read until the tile finishes %.0f %%, 8x8 blocks %.0f %%\n", 100 * fin / T, 100. * read / L, 25. * read8 / L);
        printf("  pixel tests with an effect %.1f %%; entries touching their tile %.0f %% (with an effect %.0f %%), 8x8 blocks %.0f %% (%.0f %%), 4x4 blocks %.0f %%\n",
               100. * used / tests, 100. * e16 / L, 100. * live16 / L, 25. * e8 / L, 25. * live8 / L, 6.25 * e4 / L);
        fflush(stdout);
    }
}
