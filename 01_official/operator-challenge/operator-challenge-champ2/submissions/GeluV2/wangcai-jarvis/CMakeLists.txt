cmake_minimum_required(VERSION 3.16.0)

project(wangcai_jarvis_gelu_v2)

find_package(ASC REQUIRED)

set(ASCEND_COMPUTE_UNIT ascend910_93 CACHE STRING "Ascend compute unit")
set(package_name custom)
set(GELU_V2_FP32_ULTRA_CORE_CAP 32 CACHE STRING
    "FP32 core cap for inputs with at least 64M elements (32, 40, or 48)")
set_property(CACHE GELU_V2_FP32_ULTRA_CORE_CAP PROPERTY STRINGS 32 40 48)
if(NOT GELU_V2_FP32_ULTRA_CORE_CAP MATCHES "^(32|40|48)$")
    message(FATAL_ERROR
        "GELU_V2_FP32_ULTRA_CORE_CAP must be one of 32, 40, or 48; got ${GELU_V2_FP32_ULTRA_CORE_CAP}")
endif()
set(GELU_V2_FP32_4M_SINGLE_BUFFER 0 CACHE STRING
    "Enable the FP32 4M single-buffer kernel candidate (0 or 1)")
set_property(CACHE GELU_V2_FP32_4M_SINGLE_BUFFER PROPERTY STRINGS 0 1)
if(NOT GELU_V2_FP32_4M_SINGLE_BUFFER MATCHES "^(0|1)$")
    message(FATAL_ERROR
        "GELU_V2_FP32_4M_SINGLE_BUFFER must be 0 or 1; got ${GELU_V2_FP32_4M_SINGLE_BUFFER}")
endif()
set(GELU_V2_FP32_4M_TILE 7168 CACHE STRING
    "Tile size for the FP32 4M single-buffer candidate")
set_property(CACHE GELU_V2_FP32_4M_TILE PROPERTY STRINGS 7168 8192 10240 11904)
if(NOT GELU_V2_FP32_4M_TILE MATCHES "^(7168|8192|10240|11904)$")
    message(FATAL_ERROR
        "GELU_V2_FP32_4M_TILE must be 7168, 8192, 10240, or 11904; got ${GELU_V2_FP32_4M_TILE}")
endif()
set(GELU_V2_FP32_SMALL_CORE_NUM 0 CACHE STRING
    "FP32 4095-4097 blockDim candidate; 0 keeps the default strategy")
set_property(CACHE GELU_V2_FP32_SMALL_CORE_NUM PROPERTY STRINGS 0 1 2 4 8)
if(NOT GELU_V2_FP32_SMALL_CORE_NUM MATCHES "^(0|1|2|4|8)$")
    message(FATAL_ERROR
        "GELU_V2_FP32_SMALL_CORE_NUM must be 0, 1, 2, 4, or 8; got ${GELU_V2_FP32_SMALL_CORE_NUM}")
endif()

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
