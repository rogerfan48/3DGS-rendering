#include "scene.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

static std::string read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// Covariance R S S^T R^T of a Gaussian with log scales and an unnormalized quaternion (w, x, y, z).
void activate(const float *scale, const float *rotation, float *covariance) {
    float norm = std::sqrt(rotation[0] * rotation[0] + rotation[1] * rotation[1] + rotation[2] * rotation[2] + rotation[3] * rotation[3]);
    float w = rotation[0] / norm, x = rotation[1] / norm, y = rotation[2] / norm, z = rotation[3] / norm;
    float r[3][3] = {
        {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
        {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
        {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)},
    };
    float m[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) m[i][j] = r[i][j] * std::exp(scale[j]);
    for (int i = 0, k = 0; i < 3; i++)
        for (int j = i; j < 3; j++) covariance[k++] = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
}

Scene load_scene(const std::string &ply) {
    FILE *f = fopen(ply.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + ply);
    Scene s;
    std::map<std::string, int> column;
    char line[256];
    while (fgets(line, sizeof line, f) && strncmp(line, "end_header", 10)) {
        char name[128];
        if (sscanf(line, "element vertex %d", &s.n) == 1) continue;
        if (sscanf(line, "property float %127s", name) == 1) column.emplace(name, (int)column.size());
    }
    int width = column.size();
    int xyz = column.at("x"), dc = column.at("f_dc_0"), rest = column.at("f_rest_0");
    int opacity = column.at("opacity"), scale = column.at("scale_0"), rotation = column.at("rot_0");
    s.position.resize(s.n), s.covariance.resize(6L * s.n), s.opacity.resize(s.n), s.sh.resize(16L * s.n);

    const int kRows = 1 << 16;
    std::vector<float> rows((long)kRows * width);
    for (int first = 0; first < s.n; first += kRows) {
        int count = std::min(kRows, s.n - first);
        if (fread(rows.data(), sizeof(float) * width, count, f) != (size_t)count) throw std::runtime_error("short file " + ply);
        for (int j = 0; j < count; j++) {
            const float *p = &rows[(long)j * width];
            long i = first + j;
            s.position[i] = {p[xyz], p[xyz + 1], p[xyz + 2]};
            s.opacity[i] = 1 / (1 + std::exp(-p[opacity]));
            activate(p + scale, p + rotation, &s.covariance[6 * i]);
            float3 *sh = &s.sh[16 * i];
            sh[0] = {p[dc], p[dc + 1], p[dc + 2]};
            for (int k = 0; k < 15; k++) sh[k + 1] = {p[rest + k], p[rest + 15 + k], p[rest + 30 + k]};
        }
    }
    fclose(f);
    return s;
}

void sort_by_position(Scene &s) {
    // Normalized by rank along each axis, so that a few far away Gaussians do not squeeze the rest into one cell.
    std::vector<uint64_t> code(s.n);
    std::vector<int> order(s.n);
    for (int axis = 0; axis < 3; axis++) {
        auto at = [&](int i) { return axis == 0 ? s.position[i].x : axis == 1 ? s.position[i].y : s.position[i].z; };
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int i, int j) { return at(i) < at(j); });
        for (int rank = 0; rank < s.n; rank++) {
            uint64_t cell = ((uint64_t)rank << 20) / s.n;
            for (int bit = 0; bit < 20; bit++) code[order[rank]] |= (cell >> bit & 1) << (3 * bit + axis);
        }
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return code[i] < code[j]; });
    Scene t = s;
    s.index.assign(order.begin(), order.end());
#pragma omp parallel for
    for (int i = 0; i < s.n; i++) {
        long from = order[i], to = i;
        s.position[to] = t.position[from], s.opacity[to] = t.opacity[from];
        std::copy_n(&t.covariance[6 * from], 6, &s.covariance[6 * to]);
        std::copy_n(&t.sh[16 * from], 16, &s.sh[16 * to]);
    }
}

// cameras.json is a flat list of objects with string, number and nested number-array values.
std::vector<Camera> load_cameras(const std::string &json) {
    std::string text = read_file(json);
    const char *p = text.c_str();
    auto numbers = [&](double *out, int count) {
        for (int i = 0; i < count; i++) {
            p += strcspn(p, "-0123456789");
            char *end;
            out[i] = strtod(p, &end);
            p = end;
        }
    };
    std::vector<Camera> cameras;
    while ((p = strchr(p, '{'))) {
        Camera c;
        double v[9];
        while (*p != '}') {
            p = strchr(p, '"') + 1;
            std::string key(p, strcspn(p, "\""));
            p += key.size() + 1;
            if (key == "img_name") {
                p = strchr(p, '"') + 1;
                c.name.assign(p, strcspn(p, "\""));
                p += c.name.size() + 1;
            } else if (key == "rotation") {
                numbers(v, 9), p += strspn(p, "] ");
                for (int i = 0; i < 9; i++) c.rotation[i / 3][i % 3] = v[i];
            } else if (key == "position") {
                numbers(c.position, 3), p += strspn(p, "] ");
            } else {
                numbers(v, 1);
                if (key == "width") c.width = v[0];
                if (key == "height") c.height = v[0];
                if (key == "fx") c.fx = v[0];
                if (key == "fy") c.fy = v[0];
            }
            p += strcspn(p, "\"}");
        }
        cameras.push_back(c);
    }
    return cameras;
}

std::vector<Camera> test_split(std::vector<Camera> cameras) {
    std::sort(cameras.begin(), cameras.end(), [](const Camera &a, const Camera &b) { return a.name < b.name; });
    std::vector<Camera> test;
    for (size_t i = 0; i < cameras.size(); i += 8) test.push_back(cameras[i]);
    return test;
}

View make_view(const Camera &c, int width, int height) {
    View v;
    v.width = width, v.height = height;
    double tan_x = c.width / (2 * c.fx), tan_y = c.height / (2 * c.fy), near = 0.01, far = 100;
    double w2c[4][4] = {}, proj[4][4] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) w2c[i][j] = c.rotation[j][i], w2c[i][3] -= c.rotation[j][i] * c.position[j];
    w2c[3][3] = 1;
    proj[0][0] = 1 / tan_x, proj[1][1] = 1 / tan_y, proj[2][2] = far / (far - near), proj[2][3] = -far * near / (far - near), proj[3][2] = 1;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double clip = 0;
            for (int k = 0; k < 4; k++) clip += proj[i][k] * w2c[k][j];
            v.world_to_cam[4 * j + i] = w2c[i][j], v.world_to_clip[4 * j + i] = clip;
        }
    v.eye = {(float)c.position[0], (float)c.position[1], (float)c.position[2]};
    v.tan_x = tan_x, v.tan_y = tan_y;
    v.focal_x = width / (2 * v.tan_x), v.focal_y = height / (2 * v.tan_y);
    return v;
}
