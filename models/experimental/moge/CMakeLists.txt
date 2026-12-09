cmake_minimum_required(VERSION 3.20)

project(demo-moge)

# demo-moge — MoGe v1 ViT-L: one image to a pointmap (SAM 3D Objects' depth model)
add_executable(${PROJECT_NAME}
    demo.cpp
)
