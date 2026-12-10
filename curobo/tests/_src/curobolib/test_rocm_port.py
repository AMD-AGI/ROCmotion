# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""ROCm port: HIPRTC kernel backend, 64-lane wavefront primitives and Warp graph capture."""

# Standard Library
from pathlib import Path

# Third Party
import pytest
import torch
import warp as wp

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="ROCm build of PyTorch required"
)

PROBE_SOURCE = r"""
#include "common/block_warp_reductions.cuh"

__global__ void wavefront_probe(const int* pred, unsigned int* ballot, float* shuffled,
                                float* reduced, int active)
{
  const int t = threadIdx.x;
  if (t >= active) {
    return;
  }
  ballot[t] = __ballot_sync(0xffffffffu, pred[t]);
  shuffled[t] = __shfl_down_sync(0xffffffffu, float(t + 1), 4u);
  reduced[t] = curobo::common::warp_reduce<float>(float(t + 1), 32);
}

template <curobo::common::ReductionOp Op>
__global__ void block_reduce_probe(const float* x, float* out, int n)
{
  __shared__ float partial[32];
  const int t = threadIdx.x;
  const float identity = curobo::common::ReductionOperator<Op>::template identity<float>();
  curobo::common::block_reduce<float, Op>(t < n ? x[t] : identity, n, partial, out);
}
"""


@pytest.fixture
def kernel_cache(tmp_path, monkeypatch):
    # CuRobo
    from curobo._src.curobolib.backends.cuda_core_backend.kernel_cache import CudaCoreKernelCache
    from curobo._src.curobolib.backends.cuda_core_backend.kernel_config import CudaCoreKernelCfg

    monkeypatch.setenv("CUROBO_HIP_KERNEL_CACHE", str(tmp_path / "hip_cache"))
    source = tmp_path / "rocm_port_probe.cu"
    source.write_text(PROBE_SOURCE)
    cfg = CudaCoreKernelCfg("common")
    cache = CudaCoreKernelCache()

    def compile_kernel(name):
        return cache.get_or_compile_kernel(
            source_files=[source],
            kernel_name=name,
            include_dirs=cfg.get_base_include_dirs(),
            compile_flags=cfg.get_compile_flags(),
        )

    return cache, compile_kernel


def _launch(cache, kernel, block, *args):
    # CuRobo
    from curobo._src.curobolib.backends.cuda_core_backend._api import LaunchConfig, launch

    stream = cache.get_stream_wrapper(torch.cuda.current_stream())
    launch(stream, LaunchConfig(grid=1, block=block), kernel, *args)
    torch.cuda.synchronize()


def test_backend_uses_hip():
    # CuRobo
    from curobo._src.curobolib.backends.cuda_core_backend import _api, hip_core

    assert _api.IS_HIP
    assert _api.Program is hip_core.Program
    assert hip_core.Device().arch.startswith("gfx")


def test_kernel_code_objects_are_cached_on_disk(kernel_cache, tmp_path, monkeypatch):
    # CuRobo
    from curobo._src.curobolib.backends.cuda_core_backend import hip_core

    cache, compile_kernel = kernel_cache
    compile_kernel("wavefront_probe")
    cached = list((tmp_path / "hip_cache").glob("*/code.hsaco"))
    assert len(cached) == 1

    # A cache hit must not need HIPRTC.
    monkeypatch.setattr(hip_core, "_rtc", None)
    cache.compiled_kernels.clear()
    assert compile_kernel("wavefront_probe") is not None


@pytest.mark.parametrize("active", [64, 40, 20])
def test_warp_primitives_use_32_lane_halves(kernel_cache, active):
    cache, compile_kernel = kernel_cache
    kernel = compile_kernel("wavefront_probe")
    pred = torch.randint(0, 2, (64,), device="cuda", dtype=torch.int32)
    ballot = torch.zeros(64, device="cuda", dtype=torch.int32)
    shuffled = torch.zeros(64, device="cuda")
    reduced = torch.zeros(64, device="cuda")
    _launch(cache, kernel, 64, pred.data_ptr(), ballot.data_ptr(), shuffled.data_ptr(),
            reduced.data_ptr(), active)

    pred, ballot = pred.cpu().tolist(), ballot.cpu().tolist()
    shuffled, reduced = shuffled.cpu().tolist(), reduced.cpu().tolist()
    for t in range(active):
        half = range(32 * (t // 32), 32 * (t // 32) + 32)
        expected_ballot = sum(1 << (i % 32) for i in half if i < active and pred[i])
        assert ballot[t] & 0xFFFFFFFF == expected_ballot, t
        src = t + 4
        expected_shuffle = float(src + 1) if (t % 32) + 4 < 32 and src < active else 0.0
        assert shuffled[t] == expected_shuffle, t
    for leader in range(0, active, 32):
        expected_sum = sum(i + 1 for i in range(leader, min(leader + 32, active)))
        assert reduced[leader] == expected_sum, leader


@pytest.mark.parametrize("n", [7, 32, 200, 256])
@pytest.mark.parametrize("op", ["SUM", "MAX"])
def test_block_reduce(kernel_cache, n, op):
    cache, compile_kernel = kernel_cache
    kernel = compile_kernel(f"block_reduce_probe<curobo::common::ReductionOp::{op}>")
    x = torch.randn(256, device="cuda")
    out = torch.zeros(1, device="cuda")
    _launch(cache, kernel, 256, x.data_ptr(), out.data_ptr(), n)
    expected = x[:n].sum() if op == "SUM" else x[:n].max()
    assert torch.allclose(out[0], expected, rtol=1e-5, atol=1e-5)


@wp.kernel
def _scale_kernel(x: wp.array(dtype=wp.float32), scale: wp.float32):
    i = wp.tid()
    x[i] = x[i] * scale


def test_warp_from_torch_inside_graph_capture():
    # CuRobo
    from curobo._src.util.warp import init_warp

    init_warp()
    x = torch.ones(256, device="cuda")

    def run():
        wp.launch(
            _scale_kernel,
            dim=x.shape[0],
            inputs=[wp.from_torch(x), 2.0],
            stream=wp.stream_from_torch(torch.cuda.current_stream()),
        )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    x.fill_(1.0)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(x, torch.full_like(x, 4.0))


def test_lm_step_solve_inside_graph_capture():
    # CuRobo
    from curobo._src.perception.optim_pose_lm import solve_lm_step

    torch.manual_seed(0)
    m = torch.randn(6, 6, device="cuda")
    jtj = m @ m.T
    jtr = torch.randn(6, device="cuda")
    damping = torch.tensor(0.1, device="cuda")
    eye = torch.eye(6, device="cuda")
    expected = torch.linalg.solve((jtj + damping * eye).cpu().double(), -jtr.cpu().double())

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        solve_lm_step(jtj, jtr, damping, eye)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        delta = solve_lm_step(jtj, jtr, damping, eye)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(delta.cpu().double(), expected, rtol=1e-4, atol=1e-5)


def test_cuda_graph_reset_is_unavailable_without_cuda(monkeypatch):
    # CuRobo
    from curobo import runtime
    from curobo._src.util.torch_util import is_cuda_graph_reset_available

    monkeypatch.setattr(runtime, "cuda_graph_reset", True)
    assert is_cuda_graph_reset_available() is False


def test_compat_header_is_prepended_on_hip():
    # CuRobo
    from curobo._src.curobolib.backends.cuda_core_backend.kernel_cache import CudaCoreKernelCache

    source = CudaCoreKernelCache()._read_sources([], [])
    assert '#include "common/rocm_warp_compat.h"' in source
    header = Path(__file__).resolve().parents[3] / "_src/curobolib/kernels/common/rocm_warp_compat.h"
    assert header.exists()
