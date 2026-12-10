# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by Advanced Micro Devices, Inc. in 2026: import the cuda.core API through _api.py, which
# selects the HIP implementation on ROCm.
from curobo._src.curobolib.backends.cuda_core_backend._api import cudart, launch

import curobo._src.runtime as runtime
from curobo._src.util.logging import log_and_raise


def launch_kernel(kernel_name, stream, config, kernel, *kernel_args):
    launch(stream, config, kernel, *kernel_args)

    if runtime.debug:
        stream_handle = stream.handle
        cudart.cudaStreamSynchronize(stream_handle)

    error = cudart.cudaGetLastError()
    if error[0] != cudart.cudaError_t.cudaSuccess:
        log_and_raise(f"Failed to launch kernel: {kernel_name}. CUDA error: {error}")
