#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <vector_types.h>

// Activated parameters of a pretrained 3DGS model, one entry per Gaussian.
struct Scene {
    int n = 0;
    std::vector<float3> position;
    std::vector<float> covariance;  // 6 per Gaussian: xx xy xz yy yz zz
    std::vector<float> opacity;
    std::vector<float3> sh;         // 16 per Gaussian: degree 0 to 3
    std::vector<uint32_t> index;    // place in the file, which orders Gaussians of equal depth; empty: as stored
};

struct Camera {
    std::string name;
    int width, height;
    double fx, fy;
    double position[3], rotation[3][3];  // camera to world
};

// What the kernels need of a camera at one image size. Matrices are stored by columns.
struct View {
    int width, height;
    float world_to_cam[16], world_to_clip[16];
    float3 eye;
    float tan_x, tan_y;      // half field of view
    float focal_x, focal_y;  // in pixels
};

Scene load_scene(const std::string &ply);
void sort_by_position(Scene &scene);  // along a Morton curve: neighbours in space become neighbours in memory
void activate(const float *scale, const float *rotation, float *covariance);
std::vector<Camera> load_cameras(const std::string &json);   // in file order
std::vector<Camera> test_split(std::vector<Camera> cameras);  // every 8th by name, as in the 3DGS paper
View make_view(const Camera &camera, int width, int height);
