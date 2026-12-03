// stress.cpp: a stand-in "game" for testing framegen without a player. A borderless 1920x1080 window titled
// "framegen stress" on the NVIDIA GPU draws a scrolling, detailed pattern with a moving disc (real motion and occlusion
// for the interpolator) and burns `cost` iterations of shader math per pixel, so the GPU load is adjustable and
// repeatable. fps_cap 0 = uncapped (GPU at 100%, the worst case for framegen).
//   stress [cost=4200] [fps_cap=0] [seconds=30] [draws=50] [fps_cap2]   prints its fps every second; fps_cap2 takes over halfway,
//   like a cutscene running at another frame rate (cost 4200 ~ 69 fps uncapped
//   on the 3050). The cost is split over `draws` full-screen draws: one giant draw lets the GPU switch to other work
//   (framegen) only every ~14 ms, which real games, made of many smaller draws, don't do.
//   STRESS_STALL=N freezes the game for 0.5 s every N seconds, like Cyberpunk's streaming stalls (the scene keeps
//   moving meanwhile, so the frame after a stall jumps). STRESS_EXTRA_PX=N makes the window N px wider than 1920.
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <winrt/base.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>

static const char* SHADER = R"(
cbuffer C : register(b0) { float t; float cost; float2 pad; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps(float4 pos : SV_Position) : SV_Target {
    float2 uv = pos.xy + float2(t * 240, t * 90);  // the background scrolls
    float3 c = 0.5 + 0.5 * sin(float3(uv.x * 0.021, uv.y * 0.033, (uv.x + uv.y) * 0.011));
    c *= 0.55 + 0.45 * fmod(floor(uv.x / 48) + floor(uv.y / 48), 2);
    float2 disc = float2(960 + 600 * sin(t * 1.3), 540 + 300 * cos(t * 0.9));  // and a disc moves across it
    if (length(pos.xy - disc) < 120) c = float3(0.95, 0.85, 0.2) * (0.7 + 0.3 * sin(pos.x * 0.2));
    float acc = 0;
    for (int i = 0; i < (int)cost; ++i) acc = sin(acc + pos.x * 1e-3 + i);
    return float4(c + acc * 1e-6, 1);
}
)";

static double now_s() {
    static const double f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return (double)x.QuadPart; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return c.QuadPart / f;
}

int main(int argc, char** argv) try {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    const float cost = argc > 1 ? (float)atof(argv[1]) : 4200.f;
    const double cap = argc > 2 ? atof(argv[2]) : 0, seconds = argc > 3 ? atof(argv[3]) : 30;
    const int draws = argc > 4 ? atoi(argv[4]) : 50;
    const double cap2 = argc > 5 ? atof(argv[5]) : cap;

    winrt::com_ptr<IDXGIFactory6> factory;
    winrt::check_hresult(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.put())));
    winrt::com_ptr<IDXGIAdapter1> adapter;
    winrt::check_hresult(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.put())));
    winrt::com_ptr<ID3D11Device> dev;
    winrt::com_ptr<ID3D11DeviceContext> ctx;
    winrt::check_hresult(D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                           dev.put(), nullptr, ctx.put()));

    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"framegen_stress";
    RegisterClassExW(&wc);
    const int W = 1920 + (getenv("STRESS_EXTRA_PX") ? atoi(getenv("STRESS_EXTRA_PX")) : 0);  // e.g. 1 = 1921 wide, like Lunar Client
    HWND w = CreateWindowExW(0, wc.lpszClassName, L"framegen stress", WS_POPUP | WS_VISIBLE, 0, 0, W, 1080, nullptr,
                             nullptr, wc.hInstance, nullptr);

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = W;
    sd.Height = 1080;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    winrt::com_ptr<IDXGISwapChain1> sc;
    winrt::check_hresult(factory->CreateSwapChainForHwnd(dev.get(), w, &sd, nullptr, nullptr, sc.put()));
    winrt::com_ptr<ID3D11Texture2D> back;
    winrt::check_hresult(sc->GetBuffer(0, IID_PPV_ARGS(back.put())));
    winrt::com_ptr<ID3D11RenderTargetView> rtv;
    winrt::check_hresult(dev->CreateRenderTargetView(back.get(), nullptr, rtv.put()));

    winrt::com_ptr<ID3DBlob> vsb, psb, err;
    for (auto [entry, target, blob] : {std::tuple{"vs", "vs_5_0", &vsb}, {"ps", "ps_5_0", &psb}})
        if (FAILED(D3DCompile(SHADER, strlen(SHADER), nullptr, nullptr, nullptr, entry, target, 0, 0, blob->put(), err.put()))) {
            printf("shader: %s\n", (const char*)err->GetBufferPointer());
            return 1;
        }
    winrt::com_ptr<ID3D11VertexShader> vs;
    winrt::com_ptr<ID3D11PixelShader> ps;
    winrt::check_hresult(dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, vs.put()));
    winrt::check_hresult(dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, ps.put()));
    D3D11_BUFFER_DESC bd{16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER};
    winrt::com_ptr<ID3D11Buffer> cb;
    winrt::check_hresult(dev->CreateBuffer(&bd, nullptr, cb.put()));
    const D3D11_VIEWPORT vp{0, 0, 1920, 1080, 0, 1};

    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    const double start = now_s();
    double next = start;
    int frames = 0, sec_frames = 0;
    double sec_t = start;
    const double stall_every = getenv("STRESS_STALL") ? atof(getenv("STRESS_STALL")) : 0;
    double next_stall = start + stall_every;
    for (MSG msg; now_s() - start < seconds; ++frames, ++sec_frames) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
        if (stall_every > 0 && now_s() >= next_stall) {
            Sleep(500);
            next_stall += stall_every;
            next = now_s();
        }
        if (now_s() - sec_t >= 1) {  // one line per second, so fps can be read against what else was running
            printf("%5.0f s  %5.1f fps\n", now_s() - start, sec_frames / (now_s() - sec_t));
            fflush(stdout);
            sec_t = now_s();
            sec_frames = 0;
        }
        if (const double c = now_s() - start < seconds / 2 ? cap : cap2; c > 0) {  // like an in-game fps limiter: sleep until this frame's slot
            next += 1 / c;
            if (const double wait = next - now_s(); wait > 0) {
                LARGE_INTEGER due;
                due.QuadPart = -(LONGLONG)(wait * 1e7);
                SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
                WaitForSingleObject(timer, INFINITE);
            } else {
                next = now_s();
            }
        }
        const float c[4] = {(float)(now_s() - start), cost / draws, 0, 0};
        ctx->UpdateSubresource(cb.get(), 0, nullptr, c, 0, 0);
        ID3D11RenderTargetView* rt = rtv.get();
        ctx->OMSetRenderTargets(1, &rt, nullptr);
        ctx->RSSetViewports(1, &vp);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs.get(), nullptr, 0);
        ctx->PSSetShader(ps.get(), nullptr, 0);
        ID3D11Buffer* b = cb.get();
        ctx->PSSetConstantBuffers(0, 1, &b);
        for (int i = 0; i < draws; ++i) ctx->Draw(3, 0);  // the load split into many draws, like a real frame's passes
        sc->Present(0, 0);
    }
    printf("stress: cost %.0f, cap %s, %.1f fps over %.0f s\n", cost, cap > 0 ? std::to_string(cap).c_str() : "none",
           frames / (now_s() - start), seconds);
    return 0;
} catch (const winrt::hresult_error& e) {
    printf("error 0x%08x\n", (unsigned)e.code());
    return 1;
}
