file(GLOB host_src ./*.cpp)

npu_op_code_gen(
    SRC ${host_src}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

npu_op_library(cust_optiling TILING ${host_src})
target_compile_definitions(cust_optiling PRIVATE
    GELU_V2_FP32_ULTRA_CORE_CAP=${GELU_V2_FP32_ULTRA_CORE_CAP}
    GELU_V2_FP32_4M_SINGLE_BUFFER=${GELU_V2_FP32_4M_SINGLE_BUFFER}
    GELU_V2_FP32_4M_TILE=${GELU_V2_FP32_4M_TILE}
    GELU_V2_FP32_SMALL_CORE_NUM=${GELU_V2_FP32_SMALL_CORE_NUM}
)

set(manual_aclnn_src
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_gelu_v2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/gelu_v2.cpp
)
npu_op_library(cust_opapi ACLNN
    ${manual_aclnn_src}
)
set_target_properties(cust_opapi PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

set(cann_package_root "$ENV{ASCEND_HOME_PATH}")
if(NOT cann_package_root AND DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(cann_package_root "${ASCEND_CANN_PACKAGE_PATH}")
endif()

target_include_directories(cust_opapi PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api
    ${cann_package_root}/aarch64-linux/include
    ${cann_package_root}/aarch64-linux/include/aclnn
    ${cann_package_root}/aarch64-linux/include/aclnnop
    ${cann_package_root}/aarch64-linux/pkg_inc
)

npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
)
