// include/strata/common/kernels/int8_mma.cuh - int8 tensor-core products (sm_80 and newer) that several kernels use.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace strata::kernels {

/// D[16 rows][8 columns] = A . B over 32 int8 values.  Lane 4 g + t holds rows g, g + 8 and column g at the values
/// 4 t.. and 16 + 4 t.., and gets rows g, g + 8 of the columns 2 t, 2 t + 1.
__device__ __forceinline__ void mma_k32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

/// The same over 16 int8 values: a lane holds the values 4 t.. only (a0: row g, a1: row g + 8, b: column g).
__device__ __forceinline__ void mma_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

}  // namespace strata::kernels
#endif
