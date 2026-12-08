cmake_minimum_required(VERSION 3.20)

project(demo-splat)

# demo-splat — renders a 3DGS PLY from orbit cameras to PNGs, or times the renderer
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} experimental-splat-shaders)
