// nvof.cu: a tiny C API over the NVIDIA Optical Flow hardware engine (NVOFA, Turing+; the runtime nvofapi64.dll ships
// with the driver, headers from github.com/NVIDIA/NVIDIAOpticalFlowSDK in third_party/NVOFA), for nvof_eval.py (ctypes).
// One session = one direction of flow between consecutive frames (temporal hints stay valid across calls).
//   nvcc -O3 -shared -o nvof.dll nvof.cu -Ithird_party/NVOFA -lcuda
#include <cuda.h>
#include <windows.h>
#include <nvOpticalFlowCuda.h>
#include <cstdio>
#include <utility>

namespace {
NV_OF_CUDA_API_FUNCTION_LIST api{};

struct Session {
    NvOFHandle of{};
    NvOFGPUBufferHandle in{}, ref{}, out{};
    CUdeviceptr in_p{}, ref_p{}, out_p{};
    size_t in_pitch{}, ref_pitch{}, out_pitch{};
    int w{}, h{}, grid{}, bpp{};
    CUevent e0{}, e1{};
};

bool ok(NV_OF_STATUS s, const char* what, NvOFHandle of = nullptr) {
    if (s == NV_OF_SUCCESS) return true;
    char msg[256] = {};
    uint32_t n = sizeof msg;
    if (of && api.nvOFGetLastError) api.nvOFGetLastError(of, msg, &n);
    fprintf(stderr, "nvof: %s failed (%d) %s\n", what, (int)s, msg);
    return false;
}

size_t pitch(NvOFGPUBufferHandle b) {
    NV_OF_CUDA_BUFFER_STRIDE_INFO si{};
    api.nvOFGPUBufferGetStrideInfo(b, &si);
    return si.strideInfo[0].strideXInBytes;
}
}  // namespace

extern "C" {

// w x h input frames, grid 1/2/4, perf 5 slow / 10 medium / 20 fast, abgr: 1 = 4-byte BGRA input, 0 = 8-bit gray.
// Uses the CUDA context current on this thread (PyTorch's). Returns a session or null.
__declspec(dllexport) void* nvof_create(int w, int h, int grid, int perf, int abgr) {
    if (!api.nvOFInit) {
        HMODULE dll = LoadLibraryA("nvofapi64.dll");
        auto create = dll ? (decltype(&NvOFAPICreateInstanceCuda))GetProcAddress(dll, "NvOFAPICreateInstanceCuda") : nullptr;
        if (!create || !ok(create(NV_OF_API_VERSION, &api), "NvOFAPICreateInstanceCuda")) return nullptr;
    }
    CUcontext ctx;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return nullptr;
    auto* s = new Session;
    s->w = w, s->h = h, s->grid = grid, s->bpp = abgr ? 4 : 1;
    if (!ok(api.nvCreateOpticalFlowCuda(ctx, &s->of), "nvCreateOpticalFlowCuda")) return nullptr;
    NV_OF_INIT_PARAMS ip{};
    ip.width = w, ip.height = h;
    ip.outGridSize = (NV_OF_OUTPUT_VECTOR_GRID_SIZE)grid;
    ip.mode = NV_OF_MODE_OPTICALFLOW;
    ip.perfLevel = (NV_OF_PERF_LEVEL)perf;
    if (!ok(api.nvOFInit(s->of, &ip), "nvOFInit", s->of)) return nullptr;
    const NV_OF_BUFFER_FORMAT fmt = abgr ? NV_OF_BUFFER_FORMAT_ABGR8 : NV_OF_BUFFER_FORMAT_GRAYSCALE8;
    NV_OF_BUFFER_DESCRIPTOR in{(uint32_t)w, (uint32_t)h, NV_OF_BUFFER_USAGE_INPUT, fmt};
    NV_OF_BUFFER_DESCRIPTOR out{(uint32_t)((w + grid - 1) / grid), (uint32_t)((h + grid - 1) / grid),
                                NV_OF_BUFFER_USAGE_OUTPUT, NV_OF_BUFFER_FORMAT_SHORT2};
    for (auto [d, b] : {std::pair{&in, &s->in}, {&in, &s->ref}, {&out, &s->out}})
        if (!ok(api.nvOFCreateGPUBufferCuda(s->of, d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, b), "nvOFCreateGPUBufferCuda", s->of))
            return nullptr;
    s->in_p = api.nvOFGPUBufferGetCUdeviceptr(s->in), s->in_pitch = pitch(s->in);
    s->ref_p = api.nvOFGPUBufferGetCUdeviceptr(s->ref), s->ref_pitch = pitch(s->ref);
    s->out_p = api.nvOFGPUBufferGetCUdeviceptr(s->out), s->out_pitch = pitch(s->out);
    cuEventCreate(&s->e0, CU_EVENT_DEFAULT);
    cuEventCreate(&s->e1, CU_EVENT_DEFAULT);
    return s;
}

// Flow from `input` to `reference` (input(x) ~ reference(x + flow)), both tightly packed w x h frames on the GPU;
// writes int16 (x, y) pairs in S10.5 fixed point (divide by 32 for pixels) to `out`, (h/grid) x (w/grid) x 2,
// all on `stream`. *ms = hardware execute time (copies excluded). Returns 0 on success.
__declspec(dllexport) int nvof_run(void* sp, const void* input, const void* reference, void* out, void* stream, float* ms) {
    auto* s = (Session*)sp;
    auto st = (CUstream)stream;
    auto copy = [&](CUdeviceptr dst, size_t dpitch, CUdeviceptr src, size_t spitch, size_t row, size_t rows) {
        CUDA_MEMCPY2D c{};
        c.srcMemoryType = c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        c.srcDevice = src, c.srcPitch = spitch, c.dstDevice = dst, c.dstPitch = dpitch;
        c.WidthInBytes = row, c.Height = rows;
        return cuMemcpy2DAsync(&c, st) == CUDA_SUCCESS;
    };
    const size_t row = (size_t)s->w * s->bpp;
    if (!copy(s->in_p, s->in_pitch, (CUdeviceptr)input, row, row, s->h) ||
        !copy(s->ref_p, s->ref_pitch, (CUdeviceptr)reference, row, row, s->h))
        return 1;
    if (!ok(api.nvOFSetIOCudaStreams(s->of, st, st), "nvOFSetIOCudaStreams", s->of)) return 2;
    NV_OF_EXECUTE_INPUT_PARAMS ei{};
    ei.inputFrame = s->in, ei.referenceFrame = s->ref;
    NV_OF_EXECUTE_OUTPUT_PARAMS eo{};
    eo.outputBuffer = s->out;
    cuEventRecord(s->e0, st);
    if (!ok(api.nvOFExecute(s->of, &ei, &eo), "nvOFExecute", s->of)) return 3;
    cuEventRecord(s->e1, st);
    const int ow = (s->w + s->grid - 1) / s->grid, oh = (s->h + s->grid - 1) / s->grid;
    if (!copy((CUdeviceptr)out, (size_t)ow * 4, s->out_p, s->out_pitch, (size_t)ow * 4, oh)) return 4;
    cuEventSynchronize(s->e1);
    cuEventElapsedTime(ms, s->e0, s->e1);
    return 0;
}

__declspec(dllexport) void nvof_destroy(void* sp) {
    auto* s = (Session*)sp;
    for (auto b : {s->in, s->ref, s->out})
        if (b) api.nvOFDestroyGPUBufferCuda(b);
    if (s->of) api.nvOFDestroy(s->of);
    cuEventDestroy(s->e0);
    cuEventDestroy(s->e1);
    delete s;
}
}
