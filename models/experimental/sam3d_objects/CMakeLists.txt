cmake_minimum_required(VERSION 3.20)

project(demo-sam3d-objects)

# demo-sam3d-objects — SAM 3D Objects' geometry stage (condition, MoT flow, ss_decoder, pose)
add_executable(${PROJECT_NAME}
    demo.cpp
)

# The peak working set (GetProcessMemoryInfo)
if(WIN32)
    target_link_libraries(${PROJECT_NAME} psapi)
endif()

# bench-sam3d-texture-ops — the SLAT flow's and decoder's heavy ops alone, at the shoe case's shapes
add_executable(bench-sam3d-texture-ops bench/bench-texture-ops.cpp)

# bench-sam3d-objects — the SS flow's wall time per evaluation and its kernels at the real shapes
add_executable(bench-sam3d-objects bench/bench-flow.cpp)

# sam3d-objects-run — one object for the desktop app (no verification; [vai3d] progress lines)
add_executable(sam3d-objects-run run.cpp)

# demo-sam3d-preprocess — the front end: MoGe (models/experimental/moge) and the ss / slat preprocessing
add_executable(demo-sam3d-preprocess
    preprocess-demo.cpp
)

# sam3d-preprocess-run — the front end for the desktop app (photo + mask -> 02_ss_input, no PyTorch)
add_executable(sam3d-preprocess-run preprocess-run.cpp)
