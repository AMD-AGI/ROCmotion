# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""HIP implementation of the cuda.core and cuda.bindings.runtime subset used by this backend.

Kernels are compiled with HIPRTC and launched with hipModuleLaunchKernel through the HIP
runtime that PyTorch has already loaded, so streams and graph capture are shared with
PyTorch. Compiled code objects are cached on disk because HIPRTC compiles are slow.
"""

# Standard Library
import ctypes
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

from curobo._src.util.logging import log_and_raise, log_info


def _loaded_library(stem: str) -> ctypes.CDLL:
    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if os.path.basename(path).startswith(stem + ".so"):
                return ctypes.CDLL(path)
    torch_lib = Path(torch.__file__).parent / "lib" / f"{stem}.so"
    if torch_lib.exists():
        return ctypes.CDLL(str(torch_lib))
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    return ctypes.CDLL(os.path.join(rocm_path, "lib", f"{stem}.so"))


_hip = None
_rtc = None


def _libs():
    global _hip, _rtc
    if _hip is None:
        _hip = _loaded_library("libamdhip64")
        _hip.hipGetErrorString.restype = ctypes.c_char_p
        _rtc = _loaded_library("libhiprtc")
        _rtc.hiprtcGetErrorString.restype = ctypes.c_char_p
    return _hip, _rtc


def _check_hip(err: int, what: str):
    if err != 0:
        hip, _ = _libs()
        log_and_raise(f"{what} failed: {hip.hipGetErrorString(err).decode()} ({err})")


def _check_rtc(err: int, what: str, prog=None):
    if err != 0:
        _, rtc = _libs()
        msg = f"{what} failed: {rtc.hiprtcGetErrorString(err).decode()}"
        if prog is not None:
            size = ctypes.c_size_t()
            rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.hiprtcGetProgramLog(prog, log)
            msg += "\n" + log.value.decode(errors="replace")
        log_and_raise(msg)


class LaunchConfig:
    def __init__(self, grid=1, block=1, shmem_size: int = 0, **_):
        self.grid = grid
        self.block = block
        self.shmem_size = int(shmem_size)


def _dim3(v) -> Tuple[int, int, int]:
    if isinstance(v, int):
        return (v, 1, 1)
    v = tuple(int(x) for x in v)
    return v + (1,) * (3 - len(v))


class Stream:
    def __init__(self, handle: int):
        self.handle = handle


class Device:
    def __init__(self, device_id: Optional[int] = None):
        self.device_id = torch.cuda.current_device() if device_id is None else device_id
        arch = torch.cuda.get_device_properties(self.device_id).gcnArchName
        self.arch = arch.split(":")[0]

    def set_current(self):
        torch.cuda.set_device(self.device_id)

    def create_stream(self, obj) -> Stream:
        return Stream(int(obj.__cuda_stream__()[1]))


class Kernel:
    def __init__(self, module: ctypes.c_void_p, function: ctypes.c_void_p):
        self._module = module
        self._function = function
        self._handle = function.value


class ObjectCode:
    def __init__(self, code: bytes, lowered_names: dict):
        hip, _ = _libs()
        self._code = ctypes.create_string_buffer(code, len(code))
        self._module = ctypes.c_void_p()
        _check_hip(hip.hipModuleLoadData(ctypes.byref(self._module), self._code), "hipModuleLoadData")
        self._lowered_names = lowered_names

    def get_kernel(self, name: str) -> Kernel:
        hip, _ = _libs()
        function = ctypes.c_void_p()
        lowered = self._lowered_names.get(name, name)
        _check_hip(
            hip.hipModuleGetFunction(ctypes.byref(function), self._module, lowered.encode()),
            f"hipModuleGetFunction({name})",
        )
        return Kernel(self._module, function)


class ProgramOptions:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def as_hiprtc_flags(self) -> list:
        kw = self.kwargs
        flags = [f"-std={kw.get('std', 'c++17')}", f"--offload-arch={kw['arch']}", "-DUSE_ROCM=1"]
        flags += [f"-I{p}" for p in kw.get("include_path", [])]
        if kw.get("debug"):
            flags += ["-O0", "-g"]
        else:
            flags += ["-O3"]
        if kw.get("ftz"):
            flags.append("-fgpu-flush-denormals-to-zero")
        if kw.get("fma"):
            flags.append("-ffp-contract=fast")
        if kw.get("prec_div") is False or kw.get("prec_sqrt") is False:
            flags.append("-fno-hip-fp32-correctly-rounded-divide-sqrt")
        return flags


def _cache_dir() -> Path:
    root = os.environ.get("CUROBO_HIP_KERNEL_CACHE")
    if root is None:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "curobo" / "hip"
    return Path(root)


class Program:
    def __init__(self, code: str, code_type: str = "c++", options: Optional[ProgramOptions] = None):
        self.code = code
        self.options = options or ProgramOptions()

    def compile(self, target_type: str = "cubin", name_expressions: Sequence[str] = ()) -> ObjectCode:
        flags = self.options.as_hiprtc_flags()
        key = hashlib.sha256()
        for part in (self.code, *flags, *name_expressions, torch.version.hip or ""):
            key.update(part.encode())
            key.update(b"\0")
        cache = _cache_dir() / key.hexdigest()
        if (cache / "code.hsaco").exists() and (cache / "names.json").exists():
            names = json.loads((cache / "names.json").read_text())
            return ObjectCode((cache / "code.hsaco").read_bytes(), names)

        _, rtc = _libs()
        prog = ctypes.c_void_p()
        _check_rtc(
            rtc.hiprtcCreateProgram(ctypes.byref(prog), self.code.encode(), b"curobo.hip", 0, None, None),
            "hiprtcCreateProgram",
        )
        try:
            for name in name_expressions:
                _check_rtc(rtc.hiprtcAddNameExpression(prog, name.encode()), "hiprtcAddNameExpression")
            c_flags = (ctypes.c_char_p * len(flags))(*[f.encode() for f in flags])
            _check_rtc(rtc.hiprtcCompileProgram(prog, len(flags), c_flags), "hiprtcCompileProgram", prog)
            names = {}
            for name in name_expressions:
                lowered = ctypes.c_char_p()
                _check_rtc(
                    rtc.hiprtcGetLoweredName(prog, name.encode(), ctypes.byref(lowered)),
                    "hiprtcGetLoweredName",
                )
                names[name] = lowered.value.decode()
            size = ctypes.c_size_t()
            _check_rtc(rtc.hiprtcGetCodeSize(prog, ctypes.byref(size)), "hiprtcGetCodeSize")
            buf = ctypes.create_string_buffer(size.value)
            _check_rtc(rtc.hiprtcGetCode(prog, buf), "hiprtcGetCode")
            code = buf.raw
        finally:
            rtc.hiprtcDestroyProgram(ctypes.byref(prog))

        try:
            cache.mkdir(parents=True, exist_ok=True)
            tmp = cache / f"code.hsaco.{os.getpid()}"
            tmp.write_bytes(code)
            (cache / f"names.json.{os.getpid()}").write_text(json.dumps(names))
            os.replace(cache / f"names.json.{os.getpid()}", cache / "names.json")
            os.replace(tmp, cache / "code.hsaco")
        except OSError as e:
            log_info(f"Could not cache HIP kernel in {cache}: {e}")
        return ObjectCode(code, names)


def _kernel_arg(value):
    # hipModuleLaunchKernel copies each parameter's size from the code object metadata,
    # so integers can be passed as 64-bit values. Scalar float parameters are 32-bit.
    if isinstance(value, float):
        return ctypes.c_float(value)
    if isinstance(value, (bool, int)):
        return ctypes.c_int64(int(value))
    if hasattr(value, "dtype") and hasattr(value, "item"):
        return _kernel_arg(value.item())
    log_and_raise(f"Unsupported kernel argument type: {type(value)}")


def launch(stream: Stream, config: LaunchConfig, kernel: Kernel, *args):
    hip, _ = _libs()
    storage = [_kernel_arg(a) for a in args]
    params = (ctypes.c_void_p * len(storage))(*[ctypes.cast(ctypes.pointer(s), ctypes.c_void_p) for s in storage])
    gx, gy, gz = _dim3(config.grid)
    bx, by, bz = _dim3(config.block)
    _check_hip(
        hip.hipModuleLaunchKernel(
            kernel._function,
            gx, gy, gz, bx, by, bz,
            ctypes.c_uint(config.shmem_size),
            ctypes.c_void_p(stream.handle),
            params,
            None,
        ),
        "hipModuleLaunchKernel",
    )


class cudart:
    """The cuda.bindings.runtime calls used by this backend, returning (error, ...) tuples."""

    class cudaError_t:
        cudaSuccess = 0

    class cudaFuncAttribute:
        cudaFuncAttributeMaxDynamicSharedMemorySize = 8

    class cudaDeviceAttr:
        cudaDevAttrMaxSharedMemoryPerBlockOptin = 75  # hipDeviceAttributeSharedMemPerBlockOptin

    @staticmethod
    def cudaStreamSynchronize(stream_handle):
        hip, _ = _libs()
        return (hip.hipStreamSynchronize(ctypes.c_void_p(int(stream_handle))),)

    @staticmethod
    def cudaGetLastError():
        hip, _ = _libs()
        return (hip.hipGetLastError(),)

    @staticmethod
    def cudaFuncSetAttribute(function, attribute, value):
        # AMD GPUs expose the full LDS to every kernel without an opt-in.
        return (0,)

    @staticmethod
    def cudaDeviceGetAttribute(attribute, device_id):
        hip, _ = _libs()
        value = ctypes.c_int()
        err = hip.hipDeviceGetAttribute(ctypes.byref(value), attribute, device_id)
        return (err, value.value)


def find_include_dir(libname: str = "nvrtc") -> Optional[str]:
    return None
