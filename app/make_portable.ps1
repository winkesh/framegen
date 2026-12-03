# make_portable.ps1: dist/Framegen-portable.zip, Framegen for another PC. Next to the exe: the app's own engines,
# built on this RTX 3050 Laptop (fastest on the same GPU; other RTX 30 cards load them too). In "engines for other RTX
# GPUs": the same models built with --hardwareCompatibilityLevel=ampere+ for any RTX 30/40/50 card (Cool 1.42 ms vs
# 1.03 here), to copy over if the first ones won't load. The Visual C++ runtime DLLs go in app-local, the settings
# start at Cool / up to 4x / no clock cap.
#   powershell -ExecutionPolicy Bypass -File app\make_portable.ps1      (after building the app; run from the repo root)
$ErrorActionPreference = "Stop"
$models = "cut_w0.75_leaky_d4", "w0.75_leaky_d6", "w1.0_leaky_d6"  # the app's MODELS, same engine file names
$env:Path = "C:\TensorRT\bin;C:\TensorRT\lib;$env:Path"
New-Item -ItemType Directory -Force portable_engines | Out-Null
foreach ($m in $models) {
    $e = "portable_engines\flow_fp16_${m}_s0.25_in4.engine"
    if (-not (Test-Path $e)) {
        trtexec.exe --onnx=flow_fp32_${m}_s0.25_in4.onnx --saveEngine=$e --fp16 --hardwareCompatibilityLevel=ampere+ | Out-Null
        if (-not (Test-Path $e)) { throw "engine build failed: $m" }
    }
}
$p = "dist\Framegen-portable"
if (Test-Path $p) { Remove-Item -Recurse -Force $p }
New-Item -ItemType Directory $p | Out-Null
Copy-Item dist\Framegen\Framegen.exe, dist\Framegen\nvinfer_10.dll $p
foreach ($m in $models) { Copy-Item "flow_fp16_${m}_s0.25_in4.engine" $p }
New-Item -ItemType Directory "$p\engines for other RTX GPUs" | Out-Null
Copy-Item portable_engines\*.engine "$p\engines for other RTX GPUs"
$crt = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory | Select-Object -Last 1
Copy-Item "$($crt.FullName)\msvcp140.dll", "$($crt.FullName)\vcruntime140.dll", "$($crt.FullName)\vcruntime140_1.dll" $p
Copy-Item app\portable_readme.txt "$p\README.txt"
"[framegen]`r`nmodel=2`r`nmultiplier=4`r`nclock_cap_mhz=0`r`n" | Set-Content -Encoding ascii -NoNewline "$p\framegen.ini"
Compress-Archive -Path $p -DestinationPath "dist\Framegen-portable.zip" -Force
"dist\Framegen-portable.zip: {0:N0} MB" -f ((Get-Item dist\Framegen-portable.zip).Length / 1MB)
