cmake_minimum_required(VERSION 3.24)
project(framegen_app CXX CUDA RC)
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

# gen.cu holds all CUDA (its warp kernel is fused_warp.cu's math on BGRA textures); framegen.cpp only includes gen.h.
# Two builds of one program: framegen.exe has a console, for scripted tests; dist/Framegen/Framegen.exe is the app people
# start, with no console window, and its folder holds all it needs (the TensorRT DLL + the engine). Not the 35 MB
# nvinfer_lean: it refuses this engine.
foreach(target framegen framegen_gui)
    add_executable(${target} framegen.cpp gen.cu framegen.rc)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CXX_OPTS}>
                                             $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/Zc:preprocessor>)
    target_compile_definitions(${target} PRIVATE ${DEFS})
    target_include_directories(${target} PRIVATE ${TRT_ROOT}/include)
    target_link_libraries(${target} PRIVATE d3d11 d2d1 dwrite dxgi dwmapi shell32 pdh windowsapp CUDA::cudart_static ${TRT_ROOT}/lib/nvinfer_10.lib)
endforeach()

set(DIST ${CMAKE_CURRENT_SOURCE_DIR}/../dist/Framegen)
set_target_properties(framegen_gui PROPERTIES OUTPUT_NAME Framegen RUNTIME_OUTPUT_DIRECTORY ${DIST})
target_link_options(framegen_gui PRIVATE /SUBSYSTEM:WINDOWS /ENTRY:wmainCRTStartup)
add_custom_command(TARGET framegen_gui POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TRT_ROOT}/bin/nvinfer_10.dll ${DIST}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/../flow_fp16_w1.0_leaky_d6_s0.25_in4.engine
            ${CMAKE_CURRENT_SOURCE_DIR}/../flow_fp16_w0.75_leaky_d6_s0.25_in4.engine
            ${CMAKE_CURRENT_SOURCE_DIR}/../flow_fp16_cut_w0.75_leaky_d4_s0.25_in4.engine ${DIST})
