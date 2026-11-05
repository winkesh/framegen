cmake_minimum_required(VERSION 3.24)
project(framegen_app CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 86)
find_package(CUDAToolkit REQUIRED)
set(TRT_ROOT C:/TensorRT CACHE PATH "TensorRT 10.x zip folder")

set(CXX_OPTS /EHsc /permissive- /W3 /utf-8)
set(DEFS UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)

add_executable(capture capture.cpp)
target_compile_options(capture PRIVATE ${CXX_OPTS})
target_compile_definitions(capture PRIVATE ${DEFS})
target_link_libraries(capture PRIVATE d3d11 dxgi windowsapp)

add_executable(stress stress.cpp)  # stand-in game with adjustable GPU load, for testing framegen without a player
target_compile_options(stress PRIVATE ${CXX_OPTS})
target_compile_definitions(stress PRIVATE ${DEFS})
target_link_libraries(stress PRIVATE d3d11 d3dcompiler dxgi windowsapp)

# gen.cu holds all CUDA (its warp kernel is fused_warp.cu's math on BGRA textures); framegen.cpp only includes gen.h
add_executable(framegen framegen.cpp gen.cu)
target_compile_options(framegen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CXX_OPTS}>
                                        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/Zc:preprocessor>)
target_compile_definitions(framegen PRIVATE ${DEFS})
target_include_directories(framegen PRIVATE ${TRT_ROOT}/include)
target_link_libraries(framegen PRIVATE d3d11 d2d1 dwrite dxgi dwmapi shell32 windowsapp CUDA::cudart_static ${TRT_ROOT}/lib/nvinfer_10.lib)
