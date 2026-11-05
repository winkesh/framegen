// capture.cpp: Stage 4 step 1. Capture a window (or the primary monitor) with Windows.Graphics.Capture into our own
// D3D11 texture on the NVIDIA GPU, and measure frame rate, interval between frames, capture latency (the frame's
// composition time -> our callback) and the callback's CPU cost. No CUDA yet.
//   capture list                      visible windows
//   capture "<title substring>" [s]   capture that window for s seconds (default 10)
//   capture monitor [s]               capture the primary monitor
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <Windows.Graphics.Capture.Interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <algorithm>
#include <cstdio>
#include <cwctype>
#include <mutex>
#include <string>
#include <vector>

namespace wgc = winrt::Windows::Graphics::Capture;
constexpr auto FMT = winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized;

static int64_t now_100ns() {  // QPC in 100 ns ticks, the clock of Direct3D11CaptureFrame::SystemRelativeTime
    static const int64_t f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x.QuadPart; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return c.QuadPart / f * 10'000'000 + c.QuadPart % f * 10'000'000 / f;
}

static std::string utf8(const std::wstring& w) {
    std::string s(WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), (int)s.size(), nullptr, nullptr);
    s.pop_back();
    return s;
}

static std::wstring lower(std::wstring s) {
    for (auto& c : s) c = (wchar_t)towlower(c);
    return s;
}

static std::wstring title_of(HWND w) {
    wchar_t buf[256];
    GetWindowTextW(w, buf, 256);
    return buf;
}

static std::vector<HWND> top_windows() {
    std::vector<HWND> out;
    EnumWindows([](HWND w, LPARAM p) -> BOOL {
        if (IsWindowVisible(w) && GetWindowTextLengthW(w) > 0 && !GetWindow(w, GW_OWNER) && w != GetConsoleWindow())
            ((std::vector<HWND>*)p)->push_back(w);
        return TRUE;
    }, (LPARAM)&out);
    return out;
}

static void report(const char* name, std::vector<int64_t> v) {  // v in 100 ns ticks
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))] / 1e4; };
    printf("  %-20s median %6.2f  p95 %6.2f  p99 %6.2f  max %6.2f ms\n", name, at(0.5), at(0.95), at(0.99), v.back() / 1e4);
}

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    if (argc < 2) {
        printf("usage: capture list | capture \"<title substring>\" [seconds] | capture monitor [seconds]\n");
        return 1;
    }
    const std::wstring target = argv[1];
    if (target == L"list") {
        for (HWND w : top_windows()) {
            RECT r;
            GetClientRect(w, &r);
            printf("  %5ldx%-5ld %s\n", r.right, r.bottom, utf8(title_of(w)).c_str());
        }
        return 0;
    }
    const int seconds = argc > 2 ? _wtoi(argv[2]) : 10;
    if (!wgc::GraphicsCaptureSession::IsSupported()) {
        printf("Windows.Graphics.Capture is not supported here\n");
        return 1;
    }

    // D3D11 device on the high-performance (NVIDIA) adapter: CUDA interop later needs the texture on that GPU
    winrt::com_ptr<IDXGIFactory6> factory;
    winrt::check_hresult(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.put())));
    winrt::com_ptr<IDXGIAdapter1> adapter;
    winrt::check_hresult(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.put())));
    DXGI_ADAPTER_DESC1 ad;
    adapter->GetDesc1(&ad);
    winrt::com_ptr<ID3D11Device> dev;
    winrt::com_ptr<ID3D11DeviceContext> ctx;
    winrt::check_hresult(D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                           nullptr, 0, D3D11_SDK_VERSION, dev.put(), nullptr, ctx.put()));
    winrt::com_ptr<::IInspectable> insp;
    winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
    const auto rtdev = insp.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();

    auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    wgc::GraphicsCaptureItem item{nullptr};
    std::string what;
    if (target == L"monitor") {
        winrt::check_hresult(interop->CreateForMonitor(MonitorFromPoint({0, 0}, MONITOR_DEFAULTTOPRIMARY),
                                                       winrt::guid_of<wgc::GraphicsCaptureItem>(), winrt::put_abi(item)));
        what = "primary monitor";
    } else {
        HWND hwnd = nullptr;
        for (HWND w : top_windows())
            if (lower(title_of(w)).find(lower(target)) != std::wstring::npos) {
                hwnd = w;
                break;
            }
        if (!hwnd) {
            printf("no visible window title contains \"%s\" (try: capture list)\n", utf8(target).c_str());
            return 1;
        }
        winrt::check_hresult(interop->CreateForWindow(hwnd, winrt::guid_of<wgc::GraphicsCaptureItem>(), winrt::put_abi(item)));
        what = "window \"" + utf8(title_of(hwnd)) + "\"";
    }

    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm);
    auto size = item.Size();
    printf("capturing %s, %dx%d, on %s, display %lu Hz, for %d s\n", what.c_str(), size.Width, size.Height,
           utf8(ad.Description).c_str(), dm.dmDisplayFrequency, seconds);

    auto pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(rtdev, FMT, 2, size);
    auto session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    try {
        session.IsBorderRequired(false);
    } catch (...) {
        printf("  note: the yellow capture border can't be turned off here\n");
    }
    try {
        session.MinUpdateInterval(winrt::Windows::Foundation::TimeSpan{10'000});  // 1 ms: don't cap the capture rate
    } catch (...) {
        printf("  note: MinUpdateInterval not available (capture may be capped)\n");
    }

    std::mutex m;
    std::vector<int64_t> frame_t, latency, cpu;
    winrt::com_ptr<ID3D11Texture2D> copy;  // our own copy of each frame: what the CUDA side will read later
    pool.FrameArrived([&](const wgc::Direct3D11CaptureFramePool& p, const auto&) {
        const int64_t t0 = now_100ns();
        std::lock_guard lock(m);
        auto frame = p.TryGetNextFrame();
        if (!frame) return;
        const int64_t ft = frame.SystemRelativeTime().count();
        auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
        winrt::com_ptr<ID3D11Texture2D> tex;
        winrt::check_hresult(access->GetInterface(IID_PPV_ARGS(tex.put())));
        D3D11_TEXTURE2D_DESC d;
        tex->GetDesc(&d);
        D3D11_TEXTURE2D_DESC cd{};
        if (copy) copy->GetDesc(&cd);
        if (!copy || cd.Width != d.Width || cd.Height != d.Height) {
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.CPUAccessFlags = 0;
            d.MiscFlags = 0;
            copy = nullptr;
            winrt::check_hresult(dev->CreateTexture2D(&d, nullptr, copy.put()));
        }
        ctx->CopyResource(copy.get(), tex.get());
        if (const auto cs = frame.ContentSize(); cs.Width != size.Width || cs.Height != size.Height) {
            size = cs;
            p.Recreate(rtdev, FMT, 2, size);
        }
        frame_t.push_back(ft);
        latency.push_back(t0 - ft);
        cpu.push_back(now_100ns() - t0);
    });
    session.StartCapture();
    Sleep(seconds * 1000);
    session.Close();
    pool.Close();

    std::lock_guard lock(m);
    if (frame_t.size() < 2) {
        printf("got %zu frames: is the window minimised, or not changing?\n", frame_t.size());
        return 1;
    }
    std::vector<int64_t> interval;
    for (size_t i = 1; i < frame_t.size(); ++i) interval.push_back(frame_t[i] - frame_t[i - 1]);
    std::vector<int64_t> sorted = interval;
    std::sort(sorted.begin(), sorted.end());
    const int64_t med = sorted[sorted.size() / 2];
    const auto gaps = std::count_if(interval.begin(), interval.end(), [&](int64_t x) { return x > med * 3 / 2; });
    printf("  %zu frames, %.1f fps, final size %dx%d, intervals > 1.5x median: %lld\n", frame_t.size(),
           (frame_t.size() - 1) * 1e7 / (frame_t.back() - frame_t.front()), size.Width, size.Height, (long long)gaps);
    report("frame interval", interval);
    report("capture latency", latency);
    report("callback CPU", cpu);
    return 0;
}
