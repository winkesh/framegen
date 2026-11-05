// framegen.cpp: the real-time app. Captures the game window (Windows.Graphics.Capture) and shows it in a borderless,
// topmost, click-through overlay exactly on top of it, measuring what that costs.
//   framegen                  playing: Ctrl+Alt+F turns it on for the window in front and off again, Ctrl+Alt+Q quits.
//                             Off while another window is in front, and off for good when the game closes.
//   framegen "<window title substring>" [seconds=20, 0 = until the hotkey] [gen|pass|dump] [delay_ms, 0 = ASAP]
//            [engine=flow_fp16_s0.25_in4.engine]     scripted test run, ignores which window is in front
//   gen:  for each new real frame B, generate the middle of (A, B), show it as soon as it is ready, and show B half a
//         (smoothed) game frame interval later. With delay_ms D instead, every frame is shown at its own game time
//         + D: the middle at (tA+tB)/2 + D, B at tB + D (D must cover capture + generation + half an interval;
//         measured: 16 ms is right at 60 fps but too short at 35 fps, and an adaptive D chased worst cases up to 34 ms).
//   pass: show the real frames only, immediately.
//         A scene cut (cut.h) or a late middle shows the real frame at once instead. Standby: near half the display
//         rate 2x doesn't fit on screen and presents queue up (measured 34.7 ms at 71 fps on 144 Hz), so real frames
//         only until the game is back under it (FRAMEGEN_AUTO=0 disables).
//   dump: like gen, and save 3 (A, middle, B) sets as raw BGRA to out/ for app_check.py.
// It loads the engine next to the repo root, built from flow_fp32_s0.25_in4.onnx, ckpt_game, which takes 1/4-res frames
// (the width-0.75 flow_fp16_w0.75_s0.25_in4.engine is 0.45 ms faster at -0.05 dB but felt less smooth in Minecraft, so it
// isn't the default). One thread does all D3D/CUDA work and never blocks on the compositor: it sleeps on a
// high-resolution timer until the next scheduled present or the next captured frame.
#include <windows.h>
#include <d3d11.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <shellapi.h>
#include <Windows.Graphics.Capture.Interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cwctype>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "cut.h"
#include "gen.h"

namespace wgc = winrt::Windows::Graphics::Capture;
constexpr auto FMT = winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized;

static int64_t qpc_to_100ns(int64_t c) {  // the clock of Direct3D11CaptureFrame::SystemRelativeTime
    static const int64_t f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x.QuadPart; }();
    return c / f * 10'000'000 + c % f * 10'000'000 / f;
}

static int64_t now_100ns() {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return qpc_to_100ns(c.QuadPart);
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

static HWND find_window(const std::wstring& part) {
    struct Ctx { std::wstring part; HWND found; } c{lower(part), nullptr};
    EnumWindows([](HWND w, LPARAM p) -> BOOL {
        auto& c = *(Ctx*)p;
        wchar_t buf[256];
        if (!IsWindowVisible(w) || GetWindow(w, GW_OWNER) || w == GetConsoleWindow() || !GetWindowTextW(w, buf, 256))
            return TRUE;
        if (lower(buf).find(c.part) == std::wstring::npos) return TRUE;
        c.found = w;
        return FALSE;
    }, (LPARAM)&c);
    return c.found;
}

static void report(const char* name, std::vector<int64_t> v, double unit = 1e4) {  // default: 100 ns ticks -> ms
    if (v.empty()) {
        printf("  %-28s no samples\n", name);
        return;
    }
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))] / unit; };
    printf("  %-28s median %6.2f  p95 %6.2f  p99 %6.2f  max %6.2f ms  (n=%zu)\n", name, at(0.5), at(0.95), at(0.99),
           v.back() / unit, v.size());
}

static winrt::com_ptr<ID3D11Texture2D> make_texture(ID3D11Device* dev, int w, int h, D3D11_USAGE usage, UINT bind, UINT cpu) {
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.MipLevels = d.ArraySize = 1;
    d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Usage = usage;
    d.BindFlags = bind;
    d.CPUAccessFlags = cpu;
    winrt::com_ptr<ID3D11Texture2D> t;
    winrt::check_hresult(dev->CreateTexture2D(&d, nullptr, t.put()));
    return t;
}

static void save_raw(ID3D11DeviceContext* ctx, ID3D11Texture2D* staging, ID3D11Texture2D* src, const std::string& path) {
    ctx->CopyResource(staging, src);
    D3D11_MAPPED_SUBRESOURCE m;
    winrt::check_hresult(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &m));
    D3D11_TEXTURE2D_DESC d;
    staging->GetDesc(&d);
    FILE* f = fopen(path.c_str(), "wb");
    for (UINT y = 0; y < d.Height; ++y) fwrite((const char*)m.pData + y * m.RowPitch, 4, d.Width, f);
    fclose(f);
    ctx->Unmap(staging, 0);
}

constexpr int HOTKEY_TOGGLE = 1, HOTKEY_QUIT = 2;

struct Opts {
    int seconds;  // 0 = until the hotkey, and overlay hidden while another window is in front
    std::wstring mode;
    int64_t fixed_delay;  // D in 100 ns ticks; 0 = ASAP pacing
    std::string engine, prio;
    double hold;
    bool tearing, standby_allowed;
};

// outlive every session: the capture callback can still be running as a session closes
static HANDLE arrived;
static std::atomic<int64_t> delivered_at{0};  // when Windows handed us the newest frame (capture callback)

// One capture + overlay session on a window, until its time is up, the hotkey, or the game closes. Everything it
// creates (including the VRAM of the engine) is gone when it returns. Returns true if the user asked to quit.
static bool run(HWND game, const Opts& o) {
    const int seconds = o.seconds;
    const std::wstring& mode = o.mode;
    const int64_t fixed_delay = o.fixed_delay;
    const std::string& engine = o.engine;
    const double hold = o.hold;
    const bool tearing = o.tearing;
    const bool generating = mode != L"pass";
    wchar_t title[256];
    GetWindowTextW(game, title, 256);

    // D3D11 on the high-performance (NVIDIA) adapter, the GPU CUDA runs on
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
    dev.as<IDXGIDevice1>()->SetMaximumFrameLatency(1);
    winrt::com_ptr<::IInspectable> insp;
    winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
    const auto rtdev = insp.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();

    // capture item: the game window; its content matches the window's extended frame bounds
    auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    wgc::GraphicsCaptureItem item{nullptr};
    winrt::check_hresult(interop->CreateForWindow(game, winrt::guid_of<wgc::GraphicsCaptureItem>(), winrt::put_abi(item)));
    const auto size = item.Size();
    if (generating && (size.Width != 1920 || size.Height != 1080)) {
        printf("\"%s\" is %dx%d; the engine needs 1920x1080 (set the game to borderless/fullscreen 1920x1080)\n",
               utf8(title).c_str(), size.Width, size.Height);
        MessageBeep(MB_ICONWARNING);
        return false;
    }
    RECT r;
    DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &r, sizeof(r));

    // our copies of the last two real frames + the generated frame, shared with CUDA
    winrt::com_ptr<ID3D11Texture2D> real[2], mid, staging;
    for (auto& t : real) t = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0);
    mid = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0);
    std::unique_ptr<Gen> gen;
    if (generating) gen = std::make_unique<Gen>(engine.c_str(), real[0].get(), real[1].get(), mid.get());
    if (mode == L"dump") {
        staging = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ);
        CreateDirectoryW(L"out", nullptr);
    }

    // overlay: borderless popup, topmost, never takes focus, mouse goes through it, hidden from screen capture
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"framegen_overlay";
    RegisterClassExW(&wc);
    HWND ov = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                              wc.lpszClassName, L"framegen overlay", WS_POPUP, r.left, r.top, size.Width, size.Height,
                              nullptr, nullptr, wc.hInstance, nullptr);
    SetLayeredWindowAttributes(ov, 0, 255, LWA_ALPHA);
    SetWindowDisplayAffinity(ov, WDA_EXCLUDEFROMCAPTURE);

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = size.Width;
    sd.Height = size.Height;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 3;  // middle + real queued to the compositor while we fill the next one
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    if (tearing) {
        BOOL ok = FALSE;
        factory.as<IDXGIFactory5>()->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &ok, sizeof(ok));
        if (!ok) throw std::runtime_error("FRAMEGEN_TEARING: this system doesn't support tearing presents");
        sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    }
    winrt::com_ptr<IDXGISwapChain1> sc;
    winrt::check_hresult(factory->CreateSwapChainForHwnd(dev.get(), ov, &sd, nullptr, nullptr, sc.put()));
    winrt::com_ptr<ID3D11Texture2D> back;
    winrt::check_hresult(sc->GetBuffer(0, IID_PPV_ARGS(back.put())));  // flip model + D3D11: buffer 0 is always the current one
    ShowWindow(ov, SW_SHOWNOACTIVATE);

    // status badge drawn into each presented frame (Direct2D on the same device), so it's visible that we're running
    winrt::com_ptr<ID2D1Factory1> d2f;
    winrt::check_hresult(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), nullptr, d2f.put_void()));
    winrt::com_ptr<ID2D1Device> d2dev;
    winrt::check_hresult(d2f->CreateDevice(dev.as<IDXGIDevice>().get(), d2dev.put()));
    winrt::com_ptr<ID2D1DeviceContext> d2;
    winrt::check_hresult(d2dev->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, d2.put()));
    const auto bp = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                                            D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_IGNORE));
    winrt::com_ptr<ID2D1Bitmap1> target;
    winrt::check_hresult(d2->CreateBitmapFromDxgiSurface(back.as<IDXGISurface>().get(), &bp, target.put()));
    d2->SetTarget(target.get());
    winrt::com_ptr<IDWriteFactory> dw;
    winrt::check_hresult(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), (IUnknown**)dw.put()));
    winrt::com_ptr<IDWriteTextFormat> font;
    winrt::check_hresult(dw->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                                              DWRITE_FONT_STRETCH_NORMAL, 16, L"en-us", font.put()));
    winrt::com_ptr<ID2D1SolidColorBrush> badge_bg, badge_on, badge_off;
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(0, 0, 0, 0.65f), badge_bg.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(0.45f, 1.f, 0.45f), badge_on.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(1.f, 0.85f, 0.3f), badge_off.put()));
    std::wstring badge = generating ? L"framegen ON" : L"framegen pass-through";

    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm);
    printf("%s \"%s\" %dx%d at (%ld,%ld), %s, display %lu Hz, D %s, %s, %d s\n", utf8(mode).c_str(), utf8(title).c_str(),
           size.Width, size.Height, r.left, r.top, utf8(ad.Description).c_str(), dm.dmDisplayFrequency,
           fixed_delay ? (std::to_string(fixed_delay / 1e4) + " ms").c_str() : "none (ASAP)",
           generating ? engine.c_str() : "no engine", seconds);
    printf("  %s, hold %.2f, tearing %s\n", o.prio.c_str(), hold, tearing ? "on" : "off");
    QUERY_USER_NOTIFICATION_STATE qs;
    if (SUCCEEDED(SHQueryUserNotificationState(&qs)) && qs == QUNS_RUNNING_D3D_FULL_SCREEN)
        printf("  warning: Windows reports exclusive fullscreen; if the badge doesn't show, set the game to borderless\n");

    auto pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(rtdev, FMT, 2, size);
    auto session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    try { session.IsBorderRequired(false); } catch (...) {}
    try { session.MinUpdateInterval(winrt::Windows::Foundation::TimeSpan{10'000}); } catch (...) {}
    const auto arrived_token = pool.FrameArrived([](auto&&, auto&&) {
        delivered_at = now_100ns();
        SetEvent(arrived);
    });
    session.StartCapture();

    // content_t: the game time a frame shows (real: its capture time; generated: halfway between its two real frames)
    struct Shown { int64_t content_t, planned_t, present_t; bool generated; };
    std::unordered_map<UINT, Shown> presents;      // present id -> what it was and when
    std::unordered_map<UINT, int64_t> displayed;   // present id -> vblank it went on screen
    struct Pending { ID3D11Texture2D* tex; int64_t at, content_t; bool generated, active; };
    Pending queue[2]{};                            // [0] the generated middle, [1] the real frame after it
    std::vector<int64_t> frame_t, arrive, delivered, picked_up, gen_us, gaps;
    int64_t interval = 0, last_ft = 0;  // smoothed game frame interval, game time of the previous frame
    int skipped = 0, stats_fail = 0, cur = 0, dumped = 0, n_cuts = 0, n_late = 0;
    bool have_prev = false, standby = false;
    CutDetector cuts;
    std::vector<float> thumbs[2];
    for (auto& t : thumbs) t.resize(3 * CutDetector::N);
    std::vector<int64_t> recent_lat;  // real frame -> screen since the last standby decision
    auto poll = [&] {
        DXGI_FRAME_STATISTICS st;
        if (FAILED(sc->GetFrameStatistics(&st))) {
            ++stats_fail;
            return;
        }
        const int64_t t = qpc_to_100ns(st.SyncQPCTime.QuadPart);
        if (displayed.emplace(st.PresentCount, t).second)
            if (auto it = presents.find(st.PresentCount); it != presents.end() && !it->second.generated)
                recent_lat.push_back(t - it->second.content_t);
    };
    int badge_presents = 0, badge_frames = 0;
    int64_t badge_t = 0;
    auto present = [&](Pending& p) {
        ctx->CopyResource(back.get(), p.tex);
        d2->BeginDraw();
        d2->FillRectangle(D2D1::RectF(8, 8, 300, 34), badge_bg.get());
        d2->DrawText(badge.c_str(), (UINT32)badge.size(), font.get(), D2D1::RectF(16, 10, 300, 34),
                     generating && !standby ? badge_on.get() : badge_off.get());
        d2->EndDraw();
        sc->Present(0, tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
        ++badge_presents;
        UINT id = 0;
        sc->GetLastPresentCount(&id);
        presents[id] = {p.content_t, p.at, now_100ns(), p.generated};
        p.active = false;
        poll();
    };
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    const HANDLE waits[2] = {arrived, timer};

    // prints everything measured since the last report and starts over, so a long session doesn't grow without limit
    const double refresh = 1e7 / dm.dmDisplayFrequency;
    int64_t report_t = now_100ns();
    auto print_report = [&] {
        const double elapsed = (now_100ns() - report_t) / 1e7;
        std::vector<int64_t> real_lat, gen_lat, real_late, gen_late;
        int shown_real = 0, shown_gen = 0;
        for (const auto& [id, t] : displayed)
            if (auto it = presents.find(id); it != presents.end()) {
                const Shown& s = it->second;
                (s.generated ? shown_gen : shown_real)++;
                (s.generated ? gen_lat : real_lat).push_back(t - s.content_t);
            }
        for (const auto& [id, s] : presents)
            if (s.planned_t) (s.generated ? gen_late : real_late).push_back(std::max<int64_t>(s.present_t - s.planned_t, 0));

        // spacing between consecutive frames on screen, in display refreshes (60 -> 120 fps on 144 Hz: ideally 1,1,1,1,2)
        std::vector<std::pair<UINT, int64_t>> order(displayed.begin(), displayed.end());
        std::sort(order.begin(), order.end());
        int spacing[4]{}, n_spacing = 0;
        for (size_t i = 1; i < order.size(); ++i)
            if (const long k = std::lround((order[i].second - order[i - 1].second) / refresh); k >= 1) {
                ++spacing[std::min(k, 4L) - 1];
                ++n_spacing;
            }

        const double game_fps = frame_t.size() > 1 ? (frame_t.size() - 1) * 1e7 / (frame_t.back() - frame_t.front()) : 0;
        int64_t longest_gap = 0;
        for (size_t i = 1; i < frame_t.size(); ++i) longest_gap = std::max(longest_gap, frame_t[i] - frame_t[i - 1]);
        printf("  game frames %zu (%.1f fps), longest gap %.0f ms, skipped as stale %d, stats failures %d, scene cuts %d, late middles %d, standby %s\n",
               frame_t.size(), game_fps, longest_gap / 1e4, skipped, stats_fail, n_cuts, n_late, standby ? "on" : "off");
        printf("  on screen: %d real + %d generated = %.1f fps shown\n", shown_real, shown_gen, (shown_real + shown_gen) / elapsed);
        if (n_spacing)
            printf("  spacing on screen: 1 refresh %.0f%%, 2 refreshes %.0f%%, 3 refreshes %.0f%%, 4+ %.0f%%\n",
                   100.0 * spacing[0] / n_spacing, 100.0 * spacing[1] / n_spacing, 100.0 * spacing[2] / n_spacing,
                   100.0 * spacing[3] / n_spacing);
        report("game frame -> our loop", arrive);
        report("  game frame -> delivered", delivered);
        report("  delivered -> picked up", picked_up);
        report("generation GPU time", gen_us, 1e3);
        report("middle -> real gap", gaps);
        report("generated: late vs plan", gen_late);
        report("real: late vs plan", real_late);
        report("real frame -> on screen", real_lat);
        report("generated frame -> screen", gen_lat);
        for (auto* v : {&frame_t, &arrive, &delivered, &picked_up, &gen_us, &gaps}) v->clear();
        presents.clear();
        displayed.clear();
        skipped = stats_fail = n_cuts = n_late = 0;
        report_t = now_100ns();
    };

    const bool follow_focus = seconds == 0;
    bool stop = false, quit = false, visible = true;
    int rate_frames = 0;  // game frames (stale ones too) since rate_t, for standby
    int64_t rate_t = now_100ns();
    const int64_t start = now_100ns(), end = seconds ? start + seconds * 10'000'000LL : INT64_MAX;
    while (!stop && now_100ns() < end && IsWindow(game)) {
        if (follow_focus) {  // the overlay is topmost: keep it (and all our work) out of the way of other windows
            if (const bool front = GetAncestor(GetForegroundWindow(), GA_ROOT) == game; front != visible) {
                ShowWindow(ov, front ? SW_SHOWNOACTIVATE : SW_HIDE);
                visible = front;
                have_prev = false;
                for (auto& p : queue) p.active = false;
            }
        }
        int64_t next = INT64_MAX;
        for (const auto& p : queue)
            if (p.active) next = std::min(next, p.at);
        DWORD n_waits = 1;
        if (next != INT64_MAX) {
            LARGE_INTEGER due;
            due.QuadPart = -std::max<int64_t>(next - now_100ns(), 1);  // relative, in 100 ns
            SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
            n_waits = 2;
        }
        MsgWaitForMultipleObjects(n_waits, waits, FALSE, 5, QS_ALLINPUT);
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_HOTKEY) {
                stop = true;
                quit = msg.wParam == HOTKEY_QUIT;
            }
            DispatchMessageW(&msg);
        }
        poll();
        for (auto& p : queue)  // [0] before [1]: the middle always goes out before its real frame
            if (p.active && now_100ns() >= p.at) present(p);

        // newest captured frame only; older queued ones are skipped
        wgc::Direct3D11CaptureFrame frame{nullptr};
        for (auto f = pool.TryGetNextFrame(); f; f = pool.TryGetNextFrame()) {
            if (frame) ++skipped;
            frame = f;
            ++rate_frames;
        }
        if (!frame) continue;
        if (!visible) {
            frame.Close();
            continue;
        }
        if (const auto cs = frame.ContentSize(); generating && (cs.Width != size.Width || cs.Height != size.Height)) {
            printf("the window changed to %dx%d; turning off (the engine needs 1920x1080)\n", cs.Width, cs.Height);
            MessageBeep(MB_ICONWARNING);
            frame.Close();
            break;
        }
        for (auto& p : queue)  // the next real frame is here: anything still queued goes out now (late)
            if (p.active) present(p);
        const int64_t t0 = now_100ns(), ft = frame.SystemRelativeTime().count();
        const int64_t prev_t = last_ft ? last_ft : ft;
        last_ft = ft;
        winrt::com_ptr<ID3D11Texture2D> tex;
        winrt::check_hresult(frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>()
                                 ->GetInterface(IID_PPV_ARGS(tex.put())));
        const auto cs = frame.ContentSize();
        const D3D11_BOX box{0, 0, 0, (UINT)std::min(cs.Width, size.Width), (UINT)std::min(cs.Height, size.Height), 1};
        ctx->CopySubresourceRegion(real[cur].get(), 0, 0, 0, 0, tex.get(), 0, &box);
        frame.Close();
        frame_t.push_back(ft);
        arrive.push_back(t0 - ft);
        const int64_t d = delivered_at.load();
        delivered.push_back(d - ft);
        picked_up.push_back(t0 - d);
        ++badge_frames;
        if (t0 - badge_t >= 5'000'000) {  // refresh the badge's numbers twice a second
            if (badge_t) {
                const double s = (t0 - badge_t) / 1e7;
                wchar_t b[96];
                swprintf(b, 96, !generating ? L"framegen pass-through · %.0f fps"
                                : standby   ? L"framegen standby · %.0f fps"
                                            : L"framegen ON · %.0f fps (game %.0f)",
                         badge_presents / s, badge_frames / s);
                badge = b;
            }
            badge_t = t0;
            badge_presents = badge_frames = 0;
        }
        if (t0 - rate_t >= 20'000'000) {  // standby decision over 2 s
            const double fps = rate_frames * 1e7 / (t0 - rate_t), half = dm.dmDisplayFrequency / 2.0;
            // Going in: real frames waiting far longer than pacing + generation explain means presents are queueing for
            // the display (the capture rate can't tell: our own blocked loop throttles it, 57 fps seen of a 76 fps game).
            // Coming out: with real frames only the capture rate is the game's, and 2x fits again under half the display rate.
            double excess = 0;
            if (!standby && recent_lat.size() >= 10 && !gen_us.empty()) {
                std::nth_element(recent_lat.begin(), recent_lat.begin() + recent_lat.size() / 2, recent_lat.end());
                excess = (double)recent_lat[recent_lat.size() / 2] - interval * hold - gen_us.back() * 10.0;
            }
            if (generating && o.standby_allowed && !fixed_delay && (standby ? fps < 0.96 * half : excess > 1.5 * refresh)) {
                standby = !standby;
                have_prev = false;
                printf("  game at %.0f fps: standby %s\n", fps, standby ? "on (real frames only)" : "off (generating)");
            }
            recent_lat.clear();
            rate_t = t0;
            rate_frames = 0;

            RECT now_r;  // follow the window if it moved
            if (SUCCEEDED(DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &now_r, sizeof(now_r))) &&
                (now_r.left != r.left || now_r.top != r.top)) {
                r = now_r;
                SetWindowPos(ov, nullptr, r.left, r.top, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
        if (t0 - report_t >= 3'000'000'000LL) print_report();  // every 5 minutes

        const bool do_gen = generating && !standby;
        bool mid_shown = false;
        if (do_gen) {
            gen->load(cur);
            if (have_prev) {
                gen->generate(1 - cur, cur);
                gen_us.push_back((int64_t)(gen->last_gpu_ms() * 1000));
                if (const int64_t gap = ft - prev_t; gap > 0 && gap < 1'000'000)  // ignore hitches over 100 ms
                    interval = interval ? (interval * 9 + gap) / 10 : gap;
            }
            gen->thumb(cur, thumbs[cur].data());
            if (have_prev) {
                const bool cut = cuts.step(thumbs[1 - cur].data(), thumbs[cur].data());
                const bool late = interval && gen_us.back() * 10 > interval * 3 / 4;  // us -> 100 ns ticks
                n_cuts += cut;
                n_late += late && !cut;
                if (mode == L"dump" && dumped < 3 && t0 - start > 30'000'000) {
                    const std::string p = "out/dump" + std::to_string(dumped++);
                    save_raw(ctx.get(), staging.get(), real[1 - cur].get(), p + "_a.bgra");
                    save_raw(ctx.get(), staging.get(), mid.get(), p + "_mid.bgra");
                    save_raw(ctx.get(), staging.get(), real[cur].get(), p + "_b.bgra");
                }
                if (!cut && !late) {
                    const int64_t mid_t = prev_t + (ft - prev_t) / 2;
                    queue[0] = {mid.get(), fixed_delay ? mid_t + fixed_delay : now_100ns(), mid_t, true, true};
                    if (!fixed_delay) present(queue[0]);  // the middle goes out as soon as it is ready
                    gaps.push_back((int64_t)(interval * hold));
                    mid_shown = true;
                }
            }
        }
        // real frame: fixed D after its game time, or `hold` (default half) a smoothed game frame interval after its
        // middle; at once if it has no middle in front of it
        const int64_t real_at = !mid_shown ? 0 : fixed_delay ? ft + fixed_delay : interval ? now_100ns() + (int64_t)(interval * hold) : 0;
        queue[1] = {real[cur].get(), real_at, ft, false, true};
        if (!real_at) present(queue[1]);
        have_prev = true;
        cur = 1 - cur;
    }
    pool.FrameArrived(arrived_token);
    session.Close();
    pool.Close();
    DestroyWindow(ov);
    CloseHandle(timer);
    print_report();
    if (!IsWindow(game)) printf("the game closed; turning off\n");
    return quit;
}

static std::string exe_dir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    std::wstring s = p;
    return utf8(s.substr(0, s.find_last_of(L'\\') + 1));
}

// the window to turn on for: whatever is in front, unless that's the desktop, the taskbar or our own console
static HWND front_window() {
    HWND w = GetAncestor(GetForegroundWindow(), GA_ROOT);
    wchar_t cls[64] = L"";
    if (w) GetClassNameW(w, cls, 64);
    const std::wstring c = cls;
    const bool shell = c == L"Progman" || c == L"WorkerW" || c == L"Shell_TrayWnd" || c == L"Shell_SecondaryTrayWnd";
    return !w || shell || w == GetConsoleWindow() ? nullptr : w;
}

int wmain(int argc, wchar_t** argv) try {
    SetConsoleOutputCP(CP_UTF8);
    setvbuf(stdout, nullptr, _IONBF, 0);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    arrived = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    Opts o;
    o.seconds = argc > 2 ? _wtoi(argv[2]) : argc > 1 ? 20 : 0;
    o.mode = argc > 3 ? argv[3] : L"gen";
    o.fixed_delay = argc > 4 ? (int64_t)(_wtof(argv[4]) * 1e4) : 0;
    o.engine = argc > 5 ? utf8(argv[5]) : exe_dir() + "..\\..\\flow_fp16_s0.25_in4.engine";

    // schedule our short GPU bursts ahead of the game's (WDDM process priority covers D3D and CUDA alike) and wake
    // our thread promptly when a frame arrives. Only the REALTIME GPU class jumps the game's queued work: measured on a
    // GPU-bound stand-in game, generation 2.4 ms vs 60 ms with HIGH (which was no better than no priority at all).
    // Falls back to HIGH if Windows refuses REALTIME. FRAMEGEN_PRIORITY=0 turns both off, =high forces HIGH (A/B runs)
    o.prio = "priority off";
    if (const char* e = getenv("FRAMEGEN_PRIORITY"); !e || strcmp(e, "0") != 0) {
        using SetGpuPriority = LONG(APIENTRY*)(HANDLE, int);
        const auto fn = (SetGpuPriority)GetProcAddress(GetModuleHandleW(L"gdi32.dll"), "D3DKMTSetProcessSchedulingPriorityClass");
        const bool want_rt = !(e && strcmp(e, "high") == 0);
        LONG st = -1;
        if (fn && want_rt) st = fn(GetCurrentProcess(), 5 /* D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME */);
        const bool rt = st == 0;
        if (fn && !rt) st = fn(GetCurrentProcess(), 4 /* D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH */);
        char b[112];
        snprintf(b, sizeof b, "GPU priority %s %s (0x%08lx), CPU priority HIGH %s", rt ? "REALTIME" : "HIGH",
                 st == 0 ? "ok" : "FAILED", (unsigned long)st,
                 SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) ? "ok" : "FAILED");
        o.prio = b;
    }
    // latency knobs for A/B runs: FRAMEGEN_HOLD = how much of a game frame interval the real frame waits after its
    // middle (0.5 = even spacing; less = lower latency, uneven spacing); FRAMEGEN_TEARING=1 presents without vsync
    const char* hold_env = getenv("FRAMEGEN_HOLD");
    o.hold = hold_env ? atof(hold_env) : 0.5;
    const char* tear_env = getenv("FRAMEGEN_TEARING");
    o.tearing = tear_env && strcmp(tear_env, "1") == 0;
    const char* auto_env = getenv("FRAMEGEN_AUTO");
    o.standby_allowed = !(auto_env && strcmp(auto_env, "0") == 0);

    const bool hotkeys = RegisterHotKey(nullptr, HOTKEY_TOGGLE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'F') &&
                         RegisterHotKey(nullptr, HOTKEY_QUIT, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'Q');
    if (argc > 1) {  // scripted test run
        HWND game = find_window(argv[1]);
        if (!game) {
            printf("no visible window title contains \"%s\"\n", utf8(argv[1]).c_str());
            return 1;
        }
        run(game, o);
        return 0;
    }
    if (!hotkeys) {
        printf("can't register Ctrl+Alt+F / Ctrl+Alt+Q: is framegen already running?\n");
        return 1;
    }
    printf("framegen ready. In your game: Ctrl+Alt+F = on/off, Ctrl+Alt+Q = quit.\n"
           "Set the game to borderless (or fullscreen) 1920x1080 with an fps cap. A green badge shows top-left when it's on.\n");
    for (MSG msg; GetMessageW(&msg, nullptr, 0, 0) > 0;) {
        if (msg.message != WM_HOTKEY) {
            DispatchMessageW(&msg);
            continue;
        }
        if (msg.wParam == HOTKEY_QUIT) break;
        HWND game = front_window();
        if (!game) {
            printf("click into your game first, then press Ctrl+Alt+F\n");
            MessageBeep(MB_ICONWARNING);
            continue;
        }
        try {  // one bad session (a protected window, a lost device) shouldn't take the app down
            if (run(game, o)) break;
        } catch (const std::exception& e) {
            printf("error: %s\n", e.what());
            MessageBeep(MB_ICONWARNING);
        } catch (const winrt::hresult_error& e) {
            printf("error 0x%08lx: %s\n", (unsigned long)e.code(), utf8(e.message().c_str()).c_str());
            MessageBeep(MB_ICONWARNING);
        }
        printf("off. Ctrl+Alt+F to turn on again, Ctrl+Alt+Q to quit.\n");
    }
    return 0;
} catch (const std::exception& e) {
    printf("error: %s\n", e.what());
    return 1;
} catch (const winrt::hresult_error& e) {
    printf("error 0x%08lx: %s\n", (unsigned long)e.code(), utf8(e.message().c_str()).c_str());
    return 1;
}
