// Pictures for the explanation page, all from real scenes: fly-through, growing splats, tile heat maps, memory order.
#define private public
#include "renderer.cu"
#undef private
#include <algorithm>
#include <string>
static std::string V;  // the project's folder

static void save(const std::string &name, const std::vector<float> &im, int w, int h) {
    FILE *f = fopen((V + "build/page/" + name + ".ppm").c_str(), "wb");
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::vector<unsigned char> out(3L * w * h);
    for (long i = 0; i < (long)w * h; i++)
        for (long c = 0; c < 3; c++) out[3 * i + c] = std::min(1.f, std::max(0.f, im[c * w * h + i])) * 255 + 0.5f;
    fwrite(out.data(), 1, out.size(), f), fclose(f);
}
static void shoot(Renderer &r, const View &v, const std::string &name) {
    float *image;
    cudaMalloc(&image, 12L * v.width * v.height);
    r.render(v, image);
    std::vector<float> host(3L * v.width * v.height);
    cudaMemcpy(host.data(), image, host.size() * 4, cudaMemcpyDeviceToHost), cudaFree(image);
    save(name, host, v.width, v.height);
}
static void dump(const std::string &name, const void *p, size_t bytes) {
    FILE *f = fopen((V + "build/page/" + name + ".bin").c_str(), "wb");
    fwrite(p, 1, bytes, f), fclose(f);
}

int main(int argc, char **argv) {
    V = std::string(argc > 1 ? argv[1] : ".") + "/";
    std::string name = "garden", path = V + "data/scenes/" + name;
    Scene file = load_scene(path + "/point_cloud.ply"), s = file;
    sort_by_position(s);
    auto all = load_cameras(path + "/cameras.json");
    auto cams = test_split(all);
    Camera c = cams[0];
    View v = make_view(c, 1600, 1600.0 * c.height / c.width + 0.5);
    {
        Renderer r(s);
        shoot(r, v, "full");
        // tile lists after exact culling, at 4K
        View big = make_view(c, 3840, 3840.0 * c.height / c.width + 0.5);
        shoot(r, big, "full4k");
        int gx = (big.width + 15) / 16, gy = (big.height + 15) / 16;
        std::vector<int2> range(gx * gy);
        cudaMemcpy(range.data(), r.b->range.data, 8L * gx * gy, cudaMemcpyDeviceToHost);
        std::vector<int> after(gx * gy), before(gx * gy);
        for (int i = 0; i < gx * gy; i++) after[i] = range[i].y - range[i].x;
        for (int i = 0; i < s.n; i++) {
            Splat g;
            if (!project(big, s.position[i], &s.covariance[6L * i], g)) continue;
            TileRect t = tiles_of(g, gx, gy);
            for (int y = t.y0; y < t.y1; y++)
                for (int x = t.x0; x < t.x1; x++) before[y * gx + x]++;
        }
        int size[2] = {gx, gy};
        dump("grid", size, 8), dump("before", before.data(), 4L * gx * gy), dump("after", after.data(), 4L * gx * gy);
        // fly-through: an orbit on the circle that fits the cameras, looking at the point nearest to all view axes
        double A[3][3] = {}, rhs[3] = {}, mean[3] = {}, up[3] = {};
        for (auto &k : all) {
            double d[3] = {k.rotation[0][2], k.rotation[1][2], k.rotation[2][2]};
            for (int i = 0; i < 3; i++) {
                mean[i] += k.position[i] / all.size(), up[i] -= k.rotation[i][1] / all.size();
                for (int j = 0; j < 3; j++) { double p = (i == j) - d[i] * d[j]; A[i][j] += p, rhs[i] += p * k.position[j]; }
            }
        }
        auto det = [](double m[3][3]) { return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]); };
        double at[3], D = det(A), n = sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
        for (int k = 0; k < 3; k++) { double B[3][3]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) B[i][j] = j == k ? rhs[i] : A[i][j]; at[k] = det(B) / D; up[k] /= n; }
        double height = 0, radius = 0, e1[3], e2[3];
        for (auto &k : all) {
            double h = 0, q = 0;
            for (int i = 0; i < 3; i++) h += (k.position[i] - at[i]) * up[i];
            for (int i = 0; i < 3; i++) { double p = k.position[i] - at[i] - h * up[i]; q += p * p; }
            height += h / all.size(), radius += sqrt(q) / all.size();
        }
        double a0 = fabs(up[0]) < 0.9 ? 1 : 0, t[3] = {a0, 1 - a0, 0}, tu = t[0] * up[0] + t[1] * up[1];
        n = 0;
        for (int i = 0; i < 3; i++) e1[i] = t[i] - tu * up[i], n += e1[i] * e1[i];
        for (int i = 0; i < 3; i++) e1[i] /= sqrt(n);
        for (int i = 0; i < 3; i++) e2[i] = up[(i + 1) % 3] * e1[(i + 2) % 3] - up[(i + 2) % 3] * e1[(i + 1) % 3];
        const int kFrames = 240;
        for (int f = 0; f < kFrames; f++) {
            double g = 2 * M_PI * f / kFrames, z[3], x[3], y[3], len = 0;
            Camera o = c;
            for (int i = 0; i < 3; i++) o.position[i] = at[i] + height * up[i] + 0.95 * radius * (cos(g) * e1[i] + sin(g) * e2[i]), z[i] = at[i] - o.position[i], len += z[i] * z[i];
            for (int i = 0; i < 3; i++) z[i] /= sqrt(len);
            len = 0;
            for (int i = 0; i < 3; i++) x[i] = z[(i + 1) % 3] * up[(i + 2) % 3] - z[(i + 2) % 3] * up[(i + 1) % 3], len += x[i] * x[i];
            for (int i = 0; i < 3; i++) x[i] /= sqrt(len);
            for (int i = 0; i < 3; i++) y[i] = z[(i + 1) % 3] * x[(i + 2) % 3] - z[(i + 2) % 3] * x[(i + 1) % 3];
            for (int i = 0; i < 3; i++) o.rotation[i][0] = x[i], o.rotation[i][1] = y[i], o.rotation[i][2] = z[i];
            o.width = 1280, o.height = 720, o.fx = o.fy = 900;
            char id[32];
            sprintf(id, "orbit_%03d", f), shoot(r, make_view(o, 1280, 720), id);
        }
    }
    // the same Gaussians, shrunk and solid
    for (float k : {0.0f, 0.12f, 0.4f}) {
        Scene t = s;
        for (auto &q : t.covariance) q *= k * k;
        if (k < 0.3f) for (auto &q : t.opacity) q = q > 0.1f ? 0.95f : 0;
        Renderer r(t);
        shoot(r, v, k == 0 ? "points" : k < 0.3f ? "small" : "medium");
    }
    // memory order seen from above: every 40th Gaussian near the middle
    for (int k = 0; k < 2; k++) {
        const Scene &q = k ? s : file;
        std::vector<float> o;
        for (int i = 0; i < q.n; i += 23) o.insert(o.end(), {q.position[i].x, q.position[i].y, q.position[i].z, (float)i / q.n});
        dump(k ? "order_morton" : "order_file", o.data(), 4 * o.size());
    }
}
