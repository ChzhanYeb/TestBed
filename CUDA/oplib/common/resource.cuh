#pragma once
// ============================================================================
//  oplib/common/resource.cuh
//  设备内存生命周期管理: 用 shared_ptr<void> 把"一组 kernel 共享的输入/输出"
//  绑定到测试用例上, 避免手工 free 造成泄漏或重复释放
// ============================================================================
#include "common.cuh"
#include <memory>
#include <vector>

namespace oplib {

// 一个可被多个 TestCase 共享的设备资源包
struct DeviceBuffers {
    std::vector<std::pair<void*, size_t>> allocs;
    ~DeviceBuffers() {
        for (auto& a : allocs) if (a.first) cudaFree(a.first);
        allocs.clear();
    }
    void* alloc(size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocs.emplace_back(p, bytes);
        return p;
    }
    void* alloc_zero(size_t bytes) {
        void* p = alloc(bytes);
        CUDA_CHECK(cudaMemset(p, 0, bytes));
        return p;
    }
};

using DevBufPtr = std::shared_ptr<DeviceBuffers>;

inline DevBufPtr make_buffers() { return std::make_shared<DeviceBuffers>(); }

}  // namespace oplib