#pragma once
#include <cmath>
#include "scene.h"

// Per-Gaussian math of 3DGS rendering, shared by the GPU kernels and the CPU reference.
#define HD __host__ __device__ __forceinline__

static const int kTile = 16, kBlock = 8;  // a tile is 2 x 2 blocks

// A Gaussian projected to the image: density exp(-(a dx^2 + 2 b dx dy + c dy^2) / 2) around (x, y).
struct Splat {
    float x, y, depth;
    float a, b, c;
    int radius;  // of the circle that bounds three standard deviations, in pixels
};

struct TileRect {
    int x0, y0, x1, y1;  // x1, y1 exclusive
    HD int count() const { return (x1 - x0) * (y1 - y0); }
};

// Where a splat's coverage reaches 1/255: the ellipse a dx^2 + 2 b dx dy + c dy^2 <= limit, within the tiles of its circle.
struct Outline {
    float x, y;
    float limit, inv_yy;  // vertical extent: dy^2 * inv_yy <= limit
    float slope, inv_a;   // chord at height dy: slope * dy +- sqrt((limit - dy^2 * inv_yy) * inv_a)
    float lean;           // height of the rightmost point; the leftmost is at -lean
    TileRect rect;
    bool exact;           // false for needles whose shape is lost to rounding: they keep the whole rectangle
};

HD float clamp(float v, float lo, float hi) { return fminf(hi, fmaxf(lo, v)); }

HD TileRect tiles_of(const Splat &s, int grid_x, int grid_y) {
    auto tile = [](float v, int n) { int t = (int)(v / kTile); return t < 0 ? 0 : t < n ? t : n; };
    return {tile(s.x - s.radius, grid_x), tile(s.y - s.radius, grid_y),
            tile(s.x + s.radius + kTile - 1, grid_x), tile(s.y + s.radius + kTile - 1, grid_y)};
}

// False if the Gaussian is behind the near plane or degenerate. With an outline, also if no pixel can reach 1/255.
HD bool project(const View &v, float3 p, const float *cov, Splat &s, float opacity = 1, Outline *o = nullptr) {
    const float *m = v.world_to_cam, *f = v.world_to_clip;
    float x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
    float y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
    float z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
    if (z <= 0.2f) return false;

    float w = 1 / (f[3] * p.x + f[7] * p.y + f[11] * p.z + f[15] + 0.0000001f);
    s.x = (((f[0] * p.x + f[4] * p.y + f[8] * p.z + f[12]) * w + 1) * v.width - 1) * 0.5f;
    s.y = (((f[1] * p.x + f[5] * p.y + f[9] * p.z + f[13]) * w + 1) * v.height - 1) * 0.5f;
    s.depth = z;

    // Rows of J W: J is the projection's Jacobian at the (clamped) centre, W the camera rotation.
    x = clamp(x / z, -1.3f * v.tan_x, 1.3f * v.tan_x) * z;
    y = clamp(y / z, -1.3f * v.tan_y, 1.3f * v.tan_y) * z;
    float jx = v.focal_x / z, jxz = -(v.focal_x * x) / (z * z);
    float jy = v.focal_y / z, jyz = -(v.focal_y * y) / (z * z);
    float3 u = {jx * m[0] + jxz * m[2], jx * m[4] + jxz * m[6], jx * m[8] + jxz * m[10]};
    float3 t = {jy * m[1] + jyz * m[2], jy * m[5] + jyz * m[6], jy * m[9] + jyz * m[10]};
    float3 cu = {cov[0] * u.x + cov[1] * u.y + cov[2] * u.z, cov[1] * u.x + cov[3] * u.y + cov[4] * u.z, cov[2] * u.x + cov[4] * u.y + cov[5] * u.z};
    float3 ct = {cov[0] * t.x + cov[1] * t.y + cov[2] * t.z, cov[1] * t.x + cov[3] * t.y + cov[4] * t.z, cov[2] * t.x + cov[4] * t.y + cov[5] * t.z};
    // 0.3 is the model's low-pass filter: every Gaussian covers about a pixel.
    float xx = u.x * cu.x + u.y * cu.y + u.z * cu.z + 0.3f;
    float xy = u.x * ct.x + u.y * ct.y + u.z * ct.z;
    float yy = t.x * ct.x + t.y * ct.y + t.z * ct.z + 0.3f;

    float det = xx * yy - xy * xy;
    if (det == 0) return false;
    float inv = 1 / det;
    s.a = yy * inv, s.b = -xy * inv, s.c = xx * inv;
    float mid = 0.5f * (xx + yy);
    float variance = mid + sqrtf(fmaxf(0.1f, mid * mid - det));  // along the longer axis
    s.radius = (int)ceilf(3 * sqrtf(variance));
    if (!o) return true;

    float limit = 2 * logf(255 * opacity) + 0.001f;
    if (!(limit > 0)) return false;
    o->x = s.x, o->y = s.y, o->limit = limit, o->inv_yy = 1 / yy, o->slope = xy / yy, o->inv_a = det / yy;
    o->lean = xy * sqrtf(limit / xx);
    o->exact = det > 1e-5f * xx * yy;
    o->rect = tiles_of(s, (v.width + kTile - 1) / kTile, (v.height + kTile - 1) / kTile);
    if (o->exact) {
        float half = sqrtf(limit * yy) + 0.01f;
        int top = (int)floorf(clamp(s.y - half, 0, 1e6f)) / kTile, bottom = (int)floorf(clamp(s.y + half, -1, 1e6f));
        if (bottom < 0) return false;
        if (top > o->rect.y0) o->rect.y0 = top;
        if (bottom / kTile + 1 < o->rect.y1) o->rect.y1 = bottom / kTile + 1;
    }
    return o->rect.x0 < o->rect.x1 && o->rect.y0 < o->rect.y1;
}

// Cheap test before the covariance is read: true only if a Gaussian with standard deviation <= p.w cannot reach the image.
HD bool certainly_outside(const View &v, float4 p) {
    const float *m = v.world_to_cam;
    float z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
    if (z <= 0.2f) return true;
    float x = (m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12]) / z, y = (m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13]) / z;
    auto outside = [&](float t, float tan, float focal, int size) {
        float slant = clamp(t, -1.3f * tan, 1.3f * tan), scale = p.w * focal / z;
        float reach = 3.34f * sqrtf(scale * scale * (1 + slant * slant) + 0.3f) + 1;  // 3.34 > sqrt(2 ln 255)
        float centre = t * focal + 0.5f * size;
        return centre + reach < 0 || centre - reach > size;
    };
    return outside(x, v.tan_x, v.focal_x, v.width) || outside(y, v.tan_y, v.focal_y, v.height);
}

// Pixel columns x0..x1 that the ellipse reaches between the rows y0 and y1. The chord's ends are concave in y, so each
// is farthest out at its extreme point, or at the edge of the band nearest to it.
HD bool columns(const Outline &o, int y0, int y1, int &x0, int &x1) {
    x0 = o.rect.x0 * kTile, x1 = o.rect.x1 * kTile - 1;
    if (!o.exact) return true;
    float lo = y0 - o.y - 0.01f, hi = y1 - o.y + 0.01f;
    float right = clamp(o.lean, lo, hi), left = clamp(-o.lean, lo, hi);
    float r2 = (o.limit - right * right * o.inv_yy) * o.inv_a, l2 = (o.limit - left * left * o.inv_yy) * o.inv_a;
    if (r2 < 0 || l2 < 0) return false;
    float l = ceilf(o.x + o.slope * left - sqrtf(l2) - 0.01f), r = floorf(o.x + o.slope * right + sqrtf(r2) + 0.01f);
    if (l > x0) x0 = l < x1 + 1 ? (int)l : x1 + 1;
    if (r < x1) x1 = r > x0 - 1 ? (int)r : x0 - 1;
    return x0 <= x1;
}

// What the splat reaches in one tile row: the tiles x0..x1 (exclusive), and the block columns in its upper and lower half.
struct RowSpan {
    int x0, x1;
    int first[2], last[2];
    // Blocks reached in tile x: bit 0 upper left, 1 upper right, 2 lower left, 3 lower right.
    HD unsigned blocks(int x) const {
        unsigned mask = 0;
        for (int half = 0; half < 2; half++)
            for (int side = 0; side < 2; side++)
                if (first[half] <= 2 * x + side && 2 * x + side <= last[half]) mask |= 1u << (2 * half + side);
        return mask;
    }
};

HD bool row_span(const Outline &o, int row, RowSpan &r) {
    int lo = 1 << 30, hi = -1;
    for (int half = 0; half < 2; half++) {
        int y = row * kTile + half * kBlock, x0, x1;
        r.first[half] = 1 << 30, r.last[half] = -1;
        if (!columns(o, y, y + kBlock - 1, x0, x1)) continue;
        r.first[half] = x0 / kBlock, r.last[half] = x1 / kBlock;
        lo = r.first[half] < lo ? r.first[half] : lo, hi = r.last[half] > hi ? r.last[half] : hi;
    }
    r.x0 = lo / 2, r.x1 = hi / 2 + 1;
    return hi >= 0;
}

// Colour seen from direction d (unit length): spherical harmonics up to degree 3.
HD float3 sh_color(const float3 *sh, float3 d) {
    float x = d.x, y = d.y, z = d.z, xx = x * x, yy = y * y, zz = z * z;
    const float basis[16] = {
        0.28209479177387814f,
        -0.4886025119029199f * y, 0.4886025119029199f * z, -0.4886025119029199f * x,
        1.0925484305920792f * x * y, -1.0925484305920792f * y * z, 0.31539156525252005f * (2 * zz - xx - yy),
        -1.0925484305920792f * x * z, 0.5462742152960396f * (xx - yy),
        -0.5900435899266435f * y * (3 * xx - yy), 2.890611442640554f * x * y * z, -0.4570457994644658f * y * (4 * zz - xx - yy),
        0.3731763325901154f * z * (2 * zz - 3 * xx - 3 * yy), -0.4570457994644658f * x * (4 * zz - xx - yy),
        1.445305721320277f * z * (xx - yy), -0.5900435899266435f * x * (xx - 3 * yy),
    };
    float3 c = {0.5f, 0.5f, 0.5f};
    for (int i = 0; i < 16; i++) c.x += basis[i] * sh[i].x, c.y += basis[i] * sh[i].y, c.z += basis[i] * sh[i].z;
    return {fmaxf(c.x, 0), fmaxf(c.y, 0), fmaxf(c.z, 0)};
}

HD float3 view_direction(const View &v, float3 p) {
    float3 d = {p.x - v.eye.x, p.y - v.eye.y, p.z - v.eye.z};
    float s = 1 / sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    return {d.x * s, d.y * s, d.z * s};
}

// Opacity of a splat at a pixel; contributions below 1/255 count as 0.
// The exponent of a needle thousands of pixels long is mostly rounding error; where that makes it positive, there is no coverage.
HD float coverage(float dx, float dy, float a, float b, float c, float opacity) {
    float exponent = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
    float alpha = fminf(0.99f, opacity * expf(exponent));
    return exponent > 0 || alpha < 1.0f / 255.0f ? 0 : alpha;
}

static const float kOpaque = 0.0001f;  // a pixel is finished when less light than this gets through
