// Unit tests. Each check compares the renderer's math with an independent definition,
// or the GPU pipeline with the CPU reference on small synthetic scenes.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <functional>
#include <random>
#include <unistd.h>
#include "renderer.h"
#include "splat.cuh"

static int failures = 0;
#define EXPECT(cond, ...)                                                     \
    do {                                                                      \
        if (!(cond)) failures++, printf("  FAILED %s: ", #cond), printf(__VA_ARGS__), printf("\n"); \
    } while (0)

static std::mt19937 rng(542200);
static float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }

static Camera camera_at(double x, double y, double z, int w, int h, bool turned = true) {
    Camera c = {"test", w, h, 1.1 * w, 1.2 * w, {x, y, z}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    if (!turned) return c;
    double a = 0.3, b = -0.2;  // a turn about y, then about x
    double ry[3][3] = {{cos(a), 0, sin(a)}, {0, 1, 0}, {-sin(a), 0, cos(a)}}, rx[3][3] = {{1, 0, 0}, {0, cos(b), -sin(b)}, {0, sin(b), cos(b)}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) c.rotation[i][j] = ry[i][0] * rx[0][j] + ry[i][1] * rx[1][j] + ry[i][2] * rx[2][j];
    return c;
}

// A point given in camera coordinates, in world coordinates.
static float3 world_point(const Camera &c, double x, double y, double z) {
    double p[3];
    for (int i = 0; i < 3; i++) p[i] = c.rotation[i][0] * x + c.rotation[i][1] * y + c.rotation[i][2] * z + c.position[i];
    return {(float)p[0], (float)p[1], (float)p[2]};
}

static void add(Scene &s, float3 p, float log_scale, float opacity, float stretch = 0) {
    float scale[3] = {log_scale + uniform(-stretch, stretch), log_scale + uniform(-stretch, stretch), log_scale + uniform(-stretch, stretch)};
    float q[4] = {uniform(-1, 1), uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)}, cov[6];
    activate(scale, q, cov);
    s.n++, s.position.push_back(p), s.opacity.push_back(opacity);
    s.covariance.insert(s.covariance.end(), cov, cov + 6);
    for (int k = 0; k < 16; k++) s.sh.push_back({uniform(-1, 1) / (k + 1), uniform(-1, 1) / (k + 1), uniform(-1, 1) / (k + 1)});
}

// Rotating each axis by the quaternion must give an eigenvector with eigenvalue exp(2 scale).
static void covariance_has_the_gaussians_axes() {
    for (int t = 0; t < 1000; t++) {
        float s[3] = {uniform(-4, 0), uniform(-4, 0), uniform(-4, 0)}, q[4] = {uniform(-1, 1), uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)}, c[6];
        activate(s, q, c);
        double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), w = q[0] / n, u[3] = {q[1] / n, q[2] / n, q[3] / n};
        for (int axis = 0; axis < 3; axis++) {
            double e[3] = {axis == 0 ? 1. : 0., axis == 1 ? 1. : 0., axis == 2 ? 1. : 0.}, v[3];
            double dot = u[0] * e[0] + u[1] * e[1] + u[2] * e[2], uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            for (int i = 0; i < 3; i++) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                v[i] = 2 * dot * u[i] + (w * w - uu) * e[i] + 2 * w * (u[j] * e[k] - u[k] * e[j]);  // v = q e q*
            }
            double cv[3] = {c[0] * v[0] + c[1] * v[1] + c[2] * v[2], c[1] * v[0] + c[3] * v[1] + c[4] * v[2], c[2] * v[0] + c[4] * v[1] + c[5] * v[2]};
            double want = exp(2.0 * s[axis]), big = exp(2.0 * fmaxf(s[0], fmaxf(s[1], s[2])));
            for (int i = 0; i < 3; i++) EXPECT(fabs(cv[i] - want * v[i]) < 1e-5 * big, "axis %d: %g vs %g", axis, cv[i], want * v[i]);
        }
    }
}

// The splat's centre and shape must match the projection of the 3D Gaussian, linearized by finite differences.
static void projection_matches_finite_differences() {
    Camera c = camera_at(0.4, -1.2, 2.5, 800, 600);
    View v = make_view(c, 800, 600);
    auto pixel = [&](double x, double y, double z, double *out) {
        out[0] = x / z * v.focal_x + v.width / 2.0 - 0.5, out[1] = y / z * v.focal_y + v.height / 2.0 - 0.5;
    };
    for (int t = 0; t < 1000; t++) {
        double z = uniform(1, 20), x = uniform(-0.4f, 0.4f) * z, y = uniform(-0.3f, 0.3f) * z;
        Scene s;
        add(s, world_point(c, x, y, z), uniform(-4, -1), 1, 1);
        Splat g;
        EXPECT(project(v, s.position[0], s.covariance.data(), g), "visible");
        double at[2], d = 1e-4, jac[2][3];
        pixel(x, y, z, at);
        EXPECT(fabs(g.x - at[0]) < 0.01 && fabs(g.y - at[1]) < 0.01, "centre (%g %g) vs (%g %g)", g.x, g.y, at[0], at[1]);
        EXPECT(fabs(g.depth - z) < 1e-4 * z, "depth %g vs %g", g.depth, z);
        for (int k = 0; k < 3; k++) {
            double hi[2], lo[2];
            pixel(x + d * (k == 0), y + d * (k == 1), z + d * (k == 2), hi), pixel(x - d * (k == 0), y - d * (k == 1), z - d * (k == 2), lo);
            jac[0][k] = (hi[0] - lo[0]) / (2 * d), jac[1][k] = (hi[1] - lo[1]) / (2 * d);
        }
        const float *m = s.covariance.data();
        double world[3][3] = {{m[0], m[1], m[2]}, {m[1], m[3], m[4]}, {m[2], m[4], m[5]}}, cam[3][3] = {}, cov[2][2] = {{0.3, 0}, {0, 0.3}};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) cam[i][j] += c.rotation[a][i] * world[a][b] * c.rotation[b][j];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) cov[i][j] += jac[i][a] * cam[a][b] * jac[j][b];
        // The splat stores the inverse of cov.
        double id00 = g.a * cov[0][0] + g.b * cov[1][0], id01 = g.a * cov[0][1] + g.b * cov[1][1], id11 = g.b * cov[0][1] + g.c * cov[1][1];
        EXPECT(fabs(id00 - 1) < 0.01 && fabs(id01) < 0.01 && fabs(id11 - 1) < 0.01, "inverse times covariance: %g %g %g", id00, id01, id11);
    }
}

static void points_behind_the_camera_are_dropped() {
    Camera c = camera_at(0, 0, 0, 640, 480);
    View v = make_view(c, 640, 480);
    Scene s;
    add(s, world_point(c, 0, 0, -3), -2, 1), add(s, world_point(c, 0, 0, 0.19), -2, 1), add(s, world_point(c, 0, 0, 0.21), -2, 1);
    Splat g;
    EXPECT(!project(v, s.position[0], &s.covariance[0], g), "behind");
    EXPECT(!project(v, s.position[1], &s.covariance[6], g), "before the near plane");
    EXPECT(project(v, s.position[2], &s.covariance[12], g), "after the near plane");
}

// Needle-shaped splats lose their shape to rounding: the exponent can come out positive, even for a form that is an ellipse.
static void coverage_never_exceeds_the_opacity() {
    const float shapes[][3] = {{-5.89647f, 8.27089f, -11.6015f}, {8.80396f, -4.59318f, 2.39634f}, {0.569704f, -0.799116f, 1.12091f}};
    for (auto &s : shapes)
        for (int t = 0; t < 100000; t++) {
            float alpha = coverage(uniform(-4000, 4000), uniform(-4000, 4000), s[0], s[1], s[2], 0.0112f);
            EXPECT(alpha <= 0.0112f, "coverage %g", alpha);
            if (alpha > 0.0112f) break;
        }
}

// Real spherical harmonics are orthonormal: integrating Y_i Y_j over the sphere gives 1 if i = j, else 0.
static void sh_basis_is_orthonormal() {
    const int kTheta = 64, kPhi = 128;
    double gram[16][16] = {};
    for (int t = 0; t < kTheta; t++)
        for (int p = 0; p < kPhi; p++) {
            double theta = M_PI * (t + 0.5) / kTheta, phi = 2 * M_PI * (p + 0.5) / kPhi;
            double area = sin(theta) * (M_PI / kTheta) * (2 * M_PI / kPhi), y[16];
            float3 d = {(float)(sin(theta) * cos(phi)), (float)(sin(theta) * sin(phi)), (float)cos(theta)};
            for (int i = 0; i < 16; i++) {
                float3 sh[16] = {};
                sh[i] = {0.25f, 0, 0};  // small enough that 0.5 + 0.25 Y stays positive
                y[i] = (sh_color(sh, d).x - 0.5) * 4;
            }
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++) gram[i][j] += y[i] * y[j] * area;
        }
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) EXPECT(fabs(gram[i][j] - (i == j)) < 0.005, "<Y%d, Y%d> = %g", i, j, gram[i][j]);
}

static void gpu_matches_cpu(const char *what, const Scene &s, const Camera &c, int w, int h) {
    View v = make_view(c, w, h);
    std::vector<float> cpu(3L * w * h), gpu(3L * w * h, -1);
    render_cpu(s, v, cpu.data());
    Scene moved = s;
    sort_by_position(moved);  // as the program does; the image must not depend on the storage order
    Renderer r(moved);
    float *image;
    cudaMalloc(&image, gpu.size() * sizeof(float));
    for (int k = 0; k < 2; k++) r.render(v, image);  // twice: buffers are reused between frames
    cudaMemcpy(gpu.data(), image, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(image);
    float worst = 0, brightest = 0;
    for (size_t i = 0; i < cpu.size(); i++) worst = fmaxf(worst, fabsf(cpu[i] - gpu[i])), brightest = fmaxf(brightest, cpu[i]);
    printf("  %-34s %4dx%-4d %6d Gaussians, max difference %.1e\n", what, w, h, s.n, worst);
    EXPECT(worst < 2e-4, "%s differs by %g", what, worst);
    EXPECT(s.n == 0 || brightest > 0, "%s is black", what);
}

static void gpu_pipeline_matches_cpu_reference() {
    Camera c = camera_at(0, 0, 0, 333, 217);  // not a multiple of the tile size
    Scene cloud, wall, stack, off;
    for (int i = 0; i < 20000; i++) {
        double z = uniform(0.5, 12);
        add(cloud, world_point(c, uniform(-0.7f, 0.7f) * z, uniform(-0.5f, 0.5f) * z, z), uniform(-5, -2), uniform(0.02f, 1), 1);
    }
    gpu_matches_cpu("random cloud", cloud, c, 333, 217);
    gpu_matches_cpu("same cloud, one tile", cloud, c, 16, 16);
    // With an unturned camera at the origin the depth is exactly z, so ties must be broken by index on both sides.
    Camera straight = camera_at(0, 0, 0, 333, 217, false);
    for (int i = 0; i < 3000; i++) add(wall, {uniform(-1, 1), uniform(-1, 1), 2.f + i % 7}, -1.5, 0.99f);
    gpu_matches_cpu("opaque layers, equal depths", wall, straight, 333, 217);
    for (int i = 0; i < 3000; i++) add(stack, world_point(c, uniform(-1, 1), uniform(-1, 1), 2 + 0.002 * i), -1.5, 0.99f);
    gpu_matches_cpu("opaque layers, distinct depths", stack, c, 333, 217);
    add(off, world_point(c, 0, 0, -2), -1, 1), add(off, world_point(c, 100, 0, 2), -3, 1), add(off, world_point(c, 1.1, 0, 2), -1, 1);
    gpu_matches_cpu("behind, outside, across the border", off, c, 333, 217);
}

static void nothing_visible_gives_black() {
    Camera c = camera_at(0, 0, 0, 64, 48);
    Scene s;
    add(s, world_point(c, 0, 0, -5), -2, 1);
    Renderer r(s);
    float *image, host[3 * 64 * 48];
    cudaMalloc(&image, sizeof host);
    r.render(make_view(c, 64, 48), image);
    cudaMemcpy(host, image, sizeof host, cudaMemcpyDeviceToHost);
    cudaFree(image);
    for (float x : host) EXPECT(x == 0, "pixel %g", x);
}

static void loader_reads_ply_and_cameras() {
    std::string dir = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/splat_unit_" + std::to_string(getpid());
    std::string ply = dir + ".ply", json = dir + ".json";
    FILE *f = fopen(ply.c_str(), "wb");
    fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex 2\n");
    std::vector<std::string> names = {"x", "y", "z", "nx", "ny", "nz"};
    for (int i = 0; i < 3; i++) names.push_back("f_dc_" + std::to_string(i));
    for (int i = 0; i < 45; i++) names.push_back("f_rest_" + std::to_string(i));
    names.push_back("opacity");
    for (int i = 0; i < 3; i++) names.push_back("scale_" + std::to_string(i));
    for (int i = 0; i < 4; i++) names.push_back("rot_" + std::to_string(i));
    for (auto &n : names) fprintf(f, "property float %s\n", n.c_str());
    fprintf(f, "end_header\n");
    for (int i = 0; i < 2; i++)
        for (size_t k = 0; k < names.size(); k++) {
            float value = 1000 * i + k;
            if (names[k] == "opacity") value = i ? 0 : 2;
            if (names[k].rfind("scale", 0) == 0) value = log(2);
            if (names[k].rfind("rot", 0) == 0) value = names[k] == "rot_0" ? 3 : 0;
            fwrite(&value, 4, 1, f);
        }
    fclose(f);
    Scene s = load_scene(ply);
    EXPECT(s.n == 2, "%d Gaussians", s.n);
    EXPECT(s.position[1].y == 1001, "y %g", s.position[1].y);
    EXPECT(fabsf(s.opacity[0] - 0.880797f) < 1e-5f && s.opacity[1] == 0.5f, "opacity %g %g", s.opacity[0], s.opacity[1]);
    EXPECT(fabsf(s.covariance[6] - 4) < 1e-5f && fabsf(s.covariance[7]) < 1e-5f, "covariance %g %g", s.covariance[6], s.covariance[7]);
    EXPECT(s.sh[0].y == 7 && s.sh[1].x == 9 && s.sh[1].y == 24 && s.sh[1].z == 39 && s.sh[15].z == 53, "SH order %g %g %g", s.sh[1].x, s.sh[1].y, s.sh[1].z);

    f = fopen(json.c_str(), "w");
    fprintf(f, "[{\"id\": 0, \"img_name\": \"b\", \"width\": 640, \"height\": 480, \"position\": [1.5, -2e-1, 3], "
               "\"rotation\": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], \"fy\": 500.5, \"fx\": 400.25}, {\"id\": 1, \"img_name\": \"a\", \"width\": 64, "
               "\"height\": 48, \"position\": [0, 0, 0], \"rotation\": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], \"fy\": 1, \"fx\": 2}]");
    fclose(f);
    std::vector<Camera> c = load_cameras(json);
    EXPECT(c.size() == 2 && c[0].name == "b" && c[1].width == 64 && c[1].fx == 2, "%zu cameras", c.size());
    EXPECT(c[0].position[1] == -0.2 && c[0].rotation[1][2] == -1 && c[0].rotation[2][1] == 1 && c[0].fx == 400.25 && c[0].fy == 500.5, "values of camera 0");
    EXPECT(test_split(c)[0].name == "a", "views are ordered by name");
    remove(ply.c_str()), remove(json.c_str());
}

int main() {
    std::pair<const char *, std::function<void()>> tests[] = {
#define TEST(f) {#f, f}
        TEST(loader_reads_ply_and_cameras), TEST(covariance_has_the_gaussians_axes), TEST(projection_matches_finite_differences),
        TEST(points_behind_the_camera_are_dropped), TEST(coverage_never_exceeds_the_opacity), TEST(sh_basis_is_orthonormal),
        TEST(nothing_visible_gives_black),
        TEST(gpu_pipeline_matches_cpu_reference),
    };
    for (auto &[name, run] : tests) {
        int before = failures;
        run();
        printf("%s %s\n", failures == before ? "ok    " : "FAILED", name);
    }
    printf("%d failure(s)\n", failures);
    return failures > 0;
}
