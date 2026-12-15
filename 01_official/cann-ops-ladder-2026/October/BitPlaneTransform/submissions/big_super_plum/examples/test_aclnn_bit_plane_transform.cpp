#include "sample_support.h"
#include "aclnn_bit_plane_transform.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({33, 1}, ACL_UINT8, 33, "x.bin", true, false, root);
            Tensor output_0_0({2, 8, 4}, ACL_UINT8, 64, "y.bin", false, false, root);
            char attr_0[] = "transpose";
            int64_t attr_1 = -1LL;
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnBitPlaneTransformGetWorkspaceSize(
                input_0_0.tensor,
                attr_0,
                attr_1,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnBitPlaneTransform(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
