#!/bin/bash
# mhc_sinkhorn_grad 算子调用示例执行脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "========================================"
echo "mhc_sinkhorn_grad 算子调用示例"
echo "========================================"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi

export ASCEND_CUSTOM_OPP_PATH="${SCRIPT_DIR}/../build/packages/vendors/mhc_sinkhorn_grad_custom"
export LD_LIBRARY_PATH="${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}"

mkdir -p "${BUILD_DIR}"
rm -f "${BUILD_DIR}/CMakeCache.txt"
cd "${BUILD_DIR}"
cmake ..
make -j$(nproc)

echo "执行调用示例..."
cd bin
./test_aclnn_mhc_sinkhorn_grad

echo "========================================"
echo "执行完成"
echo "========================================"
