#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <cuda_runtime.h>
#include "renderer.h"

// Same image sizes as tools/scene.py: the paper's evaluation size, or 3840 pixels wide.
static void image_size(const std::string &scene, const Camera &c, const std::string &res, int &w, int &h) {
    auto in = [&](std::initializer_list<const char *> names) { return std::find(names.begin(), names.end(), scene) != names.end(); };
    double s = std::min(1.0, 1600.0 / c.width);
    if (in({"bicycle", "flowers", "garden", "stump", "treehill"})) s = 1 / 4.0;
    if (in({"bonsai", "counter", "kitchen", "room"})) s = 1 / 2.0;
    if (res == "4k") s = 3840.0 / c.width;
    w = c.width * s + 0.5, h = c.height * s + 0.5;
}

static void write_ppm(const std::string &path, const std::vector<float> &image, int w, int h) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return perror(path.c_str());
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::vector<unsigned char> row(3 * w);
    for (long y = 0; y < h; y++) {
        for (long x = 0; x < w; x++)
            for (long c = 0; c < 3; c++) row[3 * x + c] = std::min(1.f, std::max(0.f, image[(c * h + y) * w + x])) * 255 + 0.5f;
        fwrite(row.data(), 1, row.size(), f);
    }
    fclose(f);
}

// PSNR over values clamped to [0, 1], and the share of 8-bit values that differ.
static void compare(const std::vector<float> &image, const std::string &path, double &psnr, int &max_step, double &differ) {
    psnr = NAN, max_step = -1, differ = NAN;
    std::vector<float> ref(image.size());
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return;
    size_t got = fread(ref.data(), sizeof(float), ref.size(), f);
    fclose(f);
    if (got != ref.size()) return;
    double mse = 0;
    long changed = 0;
    max_step = 0;
#pragma omp parallel for reduction(+ : mse, changed) reduction(max : max_step)
    for (size_t i = 0; i < ref.size(); i++) {
        float a = std::min(1.f, std::max(0.f, image[i])), r = std::min(1.f, std::max(0.f, ref[i]));
        int step = abs((int)(a * 255 + 0.5f) - (int)(r * 255 + 0.5f));
        mse += (double)(a - r) * (a - r), changed += step > 0, max_step = std::max(max_step, step);
    }
    psnr = -10 * log10(mse / ref.size()), differ = (double)changed / ref.size();
}

int main(int argc, char **argv) {
    std::string res = "std", refs, out;
    int repeat = 5, only = -1;
    bool profile = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--res") res = argv[++i];
        else if (a == "--ref") refs = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--repeat") repeat = atoi(argv[++i]);
        else if (a == "--view") only = atoi(argv[++i]);
        else if (a == "--profile") profile = true;
        else paths.push_back(a);
    }
    if (paths.empty()) {
        fprintf(stderr, "usage: splat [--res std|4k] [--ref dir] [--out dir] [--repeat n] [--view i] [--profile] <scene dir>...\n");
        return 1;
    }
    for (const std::string &path : paths) {
        std::string name = path.substr(path.find_last_of('/', path.size() - 2) + 1);
        if (name.back() == '/') name.pop_back();
        Scene scene = load_scene(path + "/point_cloud.ply");
        sort_by_position(scene);
        std::vector<Camera> cameras = test_split(load_cameras(path + "/cameras.json"));
        Renderer renderer(scene);
        float *image = nullptr;
        size_t capacity = 0;
        std::vector<double> means;
        FrameStats total;
        int w = 0, h = 0, views = 0;
        for (int i = 0; i < (int)cameras.size(); i++) {
            if (only >= 0 && i != only) continue;
            image_size(name, cameras[i], res, w, h);
            size_t pixels = 3L * w * h;
            if (pixels > capacity) cudaFree(image), cudaMalloc(&image, pixels * sizeof(float)), capacity = pixels;
            View view = make_view(cameras[i], w, h);
            std::vector<double> ms;
            for (int k = 0; k <= repeat; k++) {
                cudaDeviceSynchronize();
                auto start = std::chrono::steady_clock::now();
                renderer.render(view, image);
                cudaDeviceSynchronize();
                if (k) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            }
            std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
            means.push_back(ms[ms.size() / 2]), views++;
            FrameStats s;
            renderer.render(view, image, &s);
            for (int k = 0; k < STAGES; k++) total.stage_ms[k] += s.stage_ms[k];
            total.entries += s.entries;

            std::string ref = refs + "/" + name + "_" + res + "_" + std::to_string(i) + ".f32";
            bool has_ref = !refs.empty() && !access(ref.c_str(), R_OK);
            if (has_ref || !out.empty()) {
                std::vector<float> host(pixels);
                cudaMemcpy(host.data(), image, pixels * sizeof(float), cudaMemcpyDeviceToHost);
                if (has_ref) {
                    double psnr, differ;
                    int step;
                    compare(host, ref, psnr, step, differ);
                    printf("ref,%s,%s,%d,psnr %.1f dB,max step %d,differing %.4f %%\n", name.c_str(), res.c_str(), i, psnr, step, 100 * differ);
                }
                if (!out.empty()) write_ppm(out + "/" + name + "_" + res + "_" + std::to_string(i) + ".ppm", host, w, h);
            }
        }
        cudaFree(image);
        double sum = 0, best = 1e9, worst = 0;
        for (double m : means) sum += m, best = std::min(best, m), worst = std::max(worst, m);
        printf("splat,%s,%s,%dx%d,%d,%.3f,%.3f,%.3f\n", name.c_str(), res.c_str(), w, h, views, sum / views, best, worst);
        if (profile) {
            printf("stages,%s,%s,entries %.2fM", name.c_str(), res.c_str(), total.entries / 1e6 / views);
            for (int k = 0; k < STAGES; k++) printf(",%s %.3f", kStageNames[k], total.stage_ms[k] / views);
            printf("\n");
        }
        fflush(stdout);
    }
}
