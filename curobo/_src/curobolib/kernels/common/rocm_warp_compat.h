/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
// cuRobo's kernels assume 32-lane warps (fullMask = 0xffffffff, threadIdx.x % 32,
// 32-bit ballots fed to __brev/__ffs). CDNA wavefronts are 64 lanes wide, so on
// ROCm the ballot, shuffle and syncwarp primitives taking a 32-bit mask are restricted to
// the caller's 32-lane half of the wavefront.
//
// Reductions also shuffle from lanes that have already returned or that sit past
// the end of the 32-lane segment. On AMD those lanes return stale VGPR contents,
// so such shuffles contribute zero instead.
//
// These are overloads rather than macros: HIP's own versions are templates on the
// mask type, and kernels define overloads of the same name for their own types.
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>
#endif

__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int pred)
{
  const unsigned long long b = __ballot(pred);
  return static_cast<unsigned>(b >> (__lane_id() & 32u));
}

__device__ __forceinline__ void __syncwarp(unsigned mask)
{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// width must be a power of two no larger than 32, as with CUDA's 32-lane warps.
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = 32)
{
  const unsigned long long active = __ballot(1);
  const unsigned lane = __lane_id();
  const T other = __shfl_down(var, delta, width);
  const unsigned src = lane + delta;
  const unsigned w = static_cast<unsigned>(width);
  const bool valid = ((lane & (w - 1u)) + delta < w) && ((active >> src) & 1ull);
  return valid ? other : static_cast<T>(0);
}
#endif
