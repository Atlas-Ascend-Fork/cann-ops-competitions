#include "sample_support.h"
#include "aclnn_gf2_poly.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({1, 1}, ACL_UINT8, 1, "a.bin", true, false, root);
            Tensor input_1_0({1, 1}, ACL_UINT8, 1, "b.bin", true, false, root);
            Tensor input_2_0({1, 2}, ACL_UINT8, 2, "t.bin", true, false, root);
            Tensor input_3_0({2}, ACL_UINT8, 2, "mod_poly.bin", true, false, root);
            Tensor output_0_0({1, 1}, ACL_UINT8, 1, "y.bin", false, false, root);
            int64_t attr_0 = 8LL;
            char attr_1[] = "mul_reduce";
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnGf2PolyGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                input_2_0.tensor,
                input_3_0.tensor,
                attr_0,
                attr_1,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnGf2Poly(workspace, size, executor, stream));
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
