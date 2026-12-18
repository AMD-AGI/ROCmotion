# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""cuda.core API used by this backend, or its HIP equivalent on ROCm builds of PyTorch."""

import torch

IS_HIP = torch.version.hip is not None

if IS_HIP:
    from curobo._src.curobolib.backends.cuda_core_backend.hip_core import (  # noqa: F401
        Device,
        LaunchConfig,
        Program,
        ProgramOptions,
        cudart,
        find_include_dir,
        launch,
    )
else:
    import cuda.bindings.runtime as cudart  # noqa: F401
    from cuda import pathfinder
    from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch  # noqa: F401

    def find_include_dir(libname: str = "nvrtc"):
        return pathfinder.find_nvidia_header_directory(libname)
