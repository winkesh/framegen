#pragma once
// gen.h: frame generation on the GPU. All CUDA and TensorRT code lives in gen.cu; this header has no CUDA types.
// Two textures holding consecutive real frames and one output texture (all BGRA8, 1920x1080, our own D3D11 textures
// on the NVIDIA GPU) are shared with CUDA once. load() turns a real frame into network input; generate() writes the
// frame halfway between two loaded frames into the output texture. Throws std::runtime_error on any failure.
struct ID3D11Texture2D;

class Gen {
public:
    Gen(const char* engine_path, ID3D11Texture2D* real0, ID3D11Texture2D* real1, ID3D11Texture2D* out);
    ~Gen();
    void load(int slot);               // real frame in texture `slot` (0 or 1) -> network input
    void generate(int prev, int cur);  // middle of the two loaded frames -> output texture
    float last_gpu_ms();               // GPU time of the last load(cur) + generate()
    void thumb(int slot, float* dst);  // 120x68 planar B,G,R thumbnail of a loaded frame, for the scene cut rule (cut.h)

private:
    struct Impl;
    Impl* p;
};
