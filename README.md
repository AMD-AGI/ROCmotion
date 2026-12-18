<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Modified by Advanced Micro Devices, Inc. in 2026: rewritten as the README of the ROCm port. -->
# ROCmotion: cuRoboV2 on AMD ROCm

English | [中文](README_zh.md)

ROCmotion is a port of [NVIDIA cuRoboV2](https://github.com/NVlabs/curobo) to AMD GPUs with ROCm. It is based on cuRoboV2 at commit `30843a4` of NVlabs/curobo `main` (tag `v0.8.0` plus 28 upstream commits) and keeps its API and its Python package, `curobo`, so code written for cuRoboV2 runs on it unchanged. Its pip distribution is named `rocmotion` instead of upstream's `nvidia-curobo`; since both install the `curobo` package, install only one of them.

It is a fork of upstream at commit `30843a4`; the commits of this port are listed under What changed. It is not an NVIDIA project and is not supported by NVIDIA. NVIDIA and CUDA are trademarks of NVIDIA Corporation.

It is separate from the community port [tomasthoresen/curobo](https://github.com/tomasthoresen/curobo), which targets the Radeon 8060S (gfx1151). This port was developed and validated on AMD Instinct MI355X (gfx950), including end to end in RoboTwin 2.0.

Like upstream, it is licensed under Apache 2.0, so it can be used commercially. The port contains no application-specific code. It was validated with upstream's test suite, against an NVIDIA B200 on the same planning workload, and in the [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) benchmark on AMD Instinct MI355X.

## What runs where

cuRoboV2 has three kinds of compute: its own CUDA C++ kernels, compiled at runtime by the default `cuda_core` backend (kinematics, self-collision, optimizer and line search, trajectory and B-spline kernels, ESDF); NVIDIA Warp kernels (pose and joint-space costs, scene collision, the perception mapper, interpolation); and PyTorch. On ROCm:

| Component | On ROCm |
|---|---|
| cuRobo kernels, `cuda_core` backend (default) | Compiled with HIPRTC at runtime, run on the GPU, can be captured in HIP graphs |
| cuRobo kernels, `pybind` backend (deprecated, `CUROBO_USE_PYBIND=1`) | Not ported |
| Warp kernels | [ROCm Warp](https://github.com/ROCm/warp) on the GPU, can be captured in HIP graphs |
| CUDA graphs (`use_cuda_graph=True`) | HIP graphs |
| CUDA graph reset (`runtime.cuda_graph_reset`) | Not available (it needs CUDA 12). It is off by default upstream as well, so the default behavior is the same as on NVIDIA. |

Unlike our port of cuRobo v0.7.8, no Warp kernel falls back to the CPU: ROCm Warp has a HIP backend.

## Results

**After the sync with upstream `30843a4`.** On an AMD Instinct MI300X (gfx942), in the `rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.12_pytorch_release_2.10.0` container (PyTorch 2.10.0+rocm7.2.3, Python 3.12) with the same ROCm Warp commit and Pinocchio, each of the 172 test files was run in its own process: 4040 passed, 2 failed, 10 skipped. The failures and skips are the ones described under Test suite below. The code before the sync, run in the same container, gave the same outcome for every test that both versions have. The kinematics kernels, which upstream rewrote, were also checked on serial chains of 8 to 128 joints against a float64 reference: tool poses, Jacobians and the gradients of both agree to a relative error of 2e-6 or better, and the backward pass rejects more than 128 joints. The rest of this section was measured before the sync, on the port of `v0.8.0`.

Test machine: AMD Instinct MI355X (gfx950), 2 × AMD EPYC 9575F, Ubuntu 22.04, amdgpu driver 6.16.6. Two software stacks:

- **Container stack** (test suite): the container from the Install section, PyTorch 2.8.0+rocm7.2.2, Python 3.10, ROCm Warp 1.13.0 at `9d0b6cf6f`.
- **RoboTwin stack** (benchmark and RoboTwin): Python 3.10.12, PyTorch 2.13.0+rocm7.1 with HIPRTC from ROCm 7.1, and the same ROCm Warp commit built with ROCm 7.2.2. Because of the version mismatch described under Install, Warp's HIP runtime version check was relaxed to accept any 7.x runtime for this stack.

**Test suite.** On the container stack, with Pinocchio installed (`pip install pin`, an optional dependency of some dynamics tests), each of the 168 test files was run in its own process (`python -m pytest -o addopts="" <file>`): 3981 passed, 2 failed, 10 skipped. The skips are upstream's: usd-core is not installed (3), and upstream marks seven tests as skipped. We have not run the whole suite in a single pytest invocation (upstream's default uses `-n 4` workers).

The two failures are edge cases in `test_wp_mesh_sdf_alignment.py` and come from a bug in ROCm Warp, not in this port: they reduce over one and three points. `wp.tile_sum` clears its per-wavefront flags with threads 0–3 of the block, so when fewer than four threads run (a launch smaller than four elements), uncleared flags from earlier kernels add stale partial sums. Clearing the flags in a loop on thread 0 fixes it, and all 13 tests in the file then pass. Pose detection with realistic point counts is not affected.

**Planning speed against an NVIDIA B200.** We measured both GPUs on the same workload: RoboTwin's scripted expert on three tasks (`beat_block_hammer`, `handover_mic`, `place_dual_shoes`, seeds 0–9, `demo_clean`), timing every planner call with a device synchronization on each side. `plan_path` plans to one pose, `plan_batch` plans to ten poses at once. Both sides run the same RoboTwin commit and planner configuration. The B200 runs upstream v0.8.0 unmodified with Warp 1.18.0. The MI355X runs v0.8.0 plus only the four porting commits (1–4 below), so both sides solve the same problems: the success rates and call counts match.

| Median | MI355X | B200 | MI355X / B200 |
|---|---|---|---|
| `plan_path` (161 / 160 calls) | 59.7 ms (90th percentile 82.2) | 43.8 ms (90th percentile 143.4) | 1.36× |
| `plan_batch`, all 10 poses solved (31 calls) | 67.1 ms | 52.6 ms | 1.28× |
| `plan_batch`, some poses unsolved (143 calls) | 569 ms | 428 ms | 1.33× |
| Planner construction (6) | 5.7 s | 4.3 s | 1.33× |
| Success, `plan_path` / `plan_batch` | 91.9% / 40.1% | 91.2% / 40.2% | |

Each side was run twice and the table shows the second run. The two MI355X runs differ by less than 1%. The first B200 run was up to 9% faster (40.1 ms for `plan_path`), which would put the ratios at 1.3–1.5×. The MI355X has fewer slow `plan_path` calls (lower 90th percentile); we have not broken this down further. With commits 5–7 enabled (the padding fix and the two IK options), `plan_path` success on this workload rises to 99.2% and `plan_batch` success to 65.9%, at the same median `plan_path` time.

All timings were taken with no other ROCm process on the machine. On this machine, ROCm processes running at the same time slow each other down severalfold even when they use different GPUs, so concurrent runs are not comparable.

**RoboTwin.** RoboTwin pins cuRobo v0.7.8; we ran it with cuRoboV2 through a small adapter in RoboTwin's planner wrapper ([`integrations/robotwin`](integrations/robotwin)), with commits 1–7 and the two IK options of commits 6 and 7 on. Commit 8 does not affect planning, the option of commit 10 was off, and commit 11 came later (it changes none of the expert's verdicts with this robot, see What changed). RoboTwin evaluates a policy only on seeds its scripted expert can solve with cuRobo, so the planner decides which seeds are evaluated. The released Fast-WAM policy scores 91.2% on Easy (50 tasks × 10 episodes) with this port, against 91.4% with our v0.7.8 port and 91.88% reported by its authors. With 500 episodes the standard error is about 1.3 percentage points.

On Hard (`demo_randomized`, cluttered scenes), 48 of the 50 tasks finished and score 89.8%. `handover_block` and `place_cans_plasticbox` hit the evaluation's 3-hour per-task limit: the evaluation renders on the CPU, and with the host saturated their policy-server connections timed out, so they have no result. On the same 48 tasks the v0.7.8 port scores 89.6% (89.2% on all 50); the authors report 91.78% on all 50. We attribute most of this gap to RoboTwin rather than the planner. In July 2026 upstream RoboTwin rewrote the instruction templates of 37 tasks (commits `41995f7` and `741ce3b`), after the policy was trained. Rerunning the eight lowest-scoring of those tasks with the old templates on the v0.7.8 port raised its estimated Hard score by about 1.5 points, an estimate biased upward because the tasks were picked by low score.

Commit 10 addresses a planner difference found on Hard. On `pick_diverse_bottles`, the expert solved only 68% of the seeds the official expert solved (96% with the v0.7.8 port). Trajectory optimization was seeded with repeated IK solutions and fell back to an arm flipped by about π. RoboTwin's collision spheres do not separate that pose from the arm's base, so in simulation the arm stalls against its base. With `distinct_trajopt_seed_distance=0.3` and `distinct_trajopt_seeds_nearest_first` (see Usage):

- Agreement of the expert with the official seed lists (the fraction of seeds where both pass or both fail) on eight Hard tasks, 80 seeds each, rises from 91.7% to 92.7%. On `pick_diverse_bottles` it rises from 88.7% to 97.5%, the same as the v0.7.8 port.
- On the six clean tasks with the lowest agreement it changes from 80.1% to 79.0%, with individual tasks moving by up to 12 points either way, because a different trajectory changes the rest of the episode. Two runs with the option gave 78.9% and 79.0%, and two runs without it on an idle machine gave 80.1%. An earlier run without it gave 77.9%; it ran alongside other evaluations, and the adapter stops retrying a plan after 10 seconds of wall-clock time, so machine load can change verdicts.
- Re-evaluating `pick_diverse_bottles` on Hard selected nine of the v0.7.8 port's ten evaluation seeds (eight without the option) and scored 50%, the same as without it (70% with the v0.7.8 port; 10 episodes each, so these scores differ by a few episodes).

**Other RoboTwin robots.** The runs above use RoboTwin's default robot, aloha-agilex. We also ran RoboTwin's scripted expert with the four other robots it ships, each as a pair of single arms, and with franka-panda and ur5-wsg as the two arms, on `beat_block_hammer` and `handover_block`, seeds 0–9, `demo_clean`. Seeds the expert solves, v0.7.8 port / this port with commit 11:

| Robot | `beat_block_hammer` | `handover_block` |
|---|---|---|
| franka-panda | 10 / 10 | 0 / 0 |
| ARX-X5 | 9 / 10 | 9 / 7 |
| ur5-wsg | 9 / 8 | 0 / 0 |
| franka-panda + ur5-wsg | 9 / 10 | 0 / 0 |
| piper | 4 / 0 | 3 / 2 |

With ten seeds, a difference of one or two is within run-to-run variation. Where both ports solve none, the task does not succeed with that robot at all. piper is the exception. Along almost the same paths, cuRoboV2's trajectories are 15–45% longer in time than v0.7.8's, and RoboTwin's piper tasks are sensitive to motion timing: slowing the v0.7.8 port's trajectories down by 1.4× lowers its `beat_block_hammer` count from 4 to 2, and speeding this port's up by 1/0.75 raises it from 0 to 4. We have not changed the timing. Two notes for other robots: cuRoboV2 requires per-joint `cspace` lists to have one value per joint, while RoboTwin's ARX-X5 and piper configs list one extra value that v0.7.8 ignores; and with two different robots, RoboTwin runs each planner in a forked process, which the v0.7.8 port only supports with the `spawn` start method.

## Install

Requirements: an AMD GPU supported by ROCm, ROCm with HIPRTC, a ROCm build of PyTorch, and ROCm Warp built against the same ROCm version as PyTorch. It has been tested on gfx950 (MI355X) and, after the upstream sync, on gfx942 (MI300X). Kernels are compiled for the GPU that PyTorch reports, so no architecture needs to be set for cuRobo itself; Warp's native library is built for the architecture given to `build_lib.py`.

The steps below are the ones the test results were produced with, in a fresh `rocm/pytorch:rocm7.2.2_ubuntu22.04_py3.10_pytorch_release_2.8.0` container (PyTorch 2.8.0+rocm7.2.2, Python 3.10). They take about 5 minutes.

```bash
docker run -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16g \
    rocm/pytorch:rocm7.2.2_ubuntu22.04_py3.10_pytorch_release_2.8.0

# ROCm Warp (the PyPI warp-lang wheel is CUDA-only)
git clone -b amd-integration https://github.com/ROCm/warp.git && cd warp
git checkout 9d0b6cf6f   # the commit this port is tested with
python build_lib.py --hip-arch=gfx950 --no-use-libmathdx --hipcc-options="-Xarch_device -fno-inline"
pip install .
cd ..

# ROCmotion (cuRoboV2 for ROCm)
git clone https://github.com/AMD-AGI/ROCmotion.git && cd ROCmotion
pip install -e ".[dev]"
python -m pytest -o addopts="" curobo/tests/_src/curobolib/test_rocm_port.py
```

Notes:

- Install ROCm Warp before cuRobo. pip then treats cuRobo's `warp-lang` requirement as satisfied and leaves ROCm Warp in place.
- `-Xarch_device -fno-inline` keeps the device compile of Warp's native library short. Without it, compiling `reduce.cu` with ROCm 7.2.2 did not finish within 15 minutes. It only affects Warp's prebuilt native code, not the kernels Warp and cuRobo compile at runtime.
- ROCm Warp disables the GPU if the HIP runtime PyTorch loads is older than the ROCm that Warp was built with, even within the same major version (it then prints that the driver is too old and runs on the CPU). Build Warp with the ROCm version of your PyTorch.
- `--no-build-isolation` is not needed: without `CUROBO_USE_PYBIND=1`, nothing is compiled at install time.

## Usage

The API is upstream's; see the [cuRobo documentation](https://nvlabs.github.io/curobo). On a ROCm build of PyTorch (`torch.version.hip` is set) the HIP code paths are selected automatically; on NVIDIA GPUs none of them are active and the package behaves as upstream at `30843a4`.

- **Kernel compilation.** cuRobo compiles each kernel with HIPRTC the first time it is used. HIPRTC is slower than NVRTC, so the code objects are cached on disk, in `$CUROBO_HIP_KERNEL_CACHE` if set, otherwise `~/.cache/curobo/hip`. For a Franka motion planner, the first run compiled 10 code objects, and construction plus `warmup()` took 13.1 s against 9.4 s with a warm cache. The cache key includes the kernel source, the compile flags, the GPU architecture and the HIP version, so a stale entry is never reused.
- **HIP graphs** work as upstream's CUDA graphs. `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`, which the v0.7.8 port needed, is not needed with the stack above. The benchmark and RoboTwin runs in Results set it.
- **Warm up** with `warmup()` before timing, as upstream recommends.

These planner options were added because of RoboTwin, but they are generic and off by default:

| `MotionPlannerCfg` option | Effect |
|---|---|
| `wrap_ik_solutions_to_current_state` | Joints whose limits span more than 2π (continuous joints, ±2π arms) have several IK solutions with the same tool pose. IK ignores the current state, so it often returns one several turns away, and trajectory optimization then plans a long sweeping motion that a position-controlled arm tracks poorly. With this option the IK solutions are moved to the 2π-equivalent closest to the current state before trajectory optimization and graph seeding. |
| `seed_ik_with_current_and_default_state` | IK seeds are random, so a target in a narrow collision-free region, such as returning a folded arm to its default pose, can be missed by all of them. With this option the current state and the default joint position are added as the first two IK seeds. |
| `distinct_trajopt_seed_distance`, `distinct_trajopt_seeds_nearest_first`, `distinct_trajopt_seed_attempt` | Many IK seeds converge to the same configuration, so the top-ranked IK solutions handed to trajectory optimization often repeat one solution and leave out other IK branches. When that solution fails, trajectory optimization can only use a distant one, such as an arm flipped by about π. With `distinct_trajopt_seed_distance` > 0, all IK solutions are requested and trajectory optimization is seeded with successful ones at least that far apart in joint space (L2, radians), taken in IK rank order or, with `distinct_trajopt_seeds_nearest_first`, nearest to the current state first. `distinct_trajopt_seed_attempt` is the first planning attempt (0-based) that uses them. |

## What changed

The commits on top of upstream `30843a4`:

1. **Compile and launch the runtime kernels with HIPRTC.** `hip_core.py` implements the subset of `cuda.core` and `cuda.bindings.runtime` that the `cuda_core` backend uses, with HIPRTC and `hipModuleLaunchKernel` through the HIP runtime PyTorch has loaded, so streams and graph capture are shared with PyTorch. `_api.py` picks `cuda.core` or the HIP implementation from the PyTorch build. `kernel_cache.py` uses gfx architecture names and skips the NVRTC header lookup on HIP.
2. **64-lane wavefronts.** cuRobo's kernels assume 32-lane warps (full masks of `0xffffffff`, `threadIdx.x % 32`, 32-bit ballots fed to `__brev` / `__ffs`). CDNA wavefronts have 64 lanes, so `rocm_warp_compat.h` restricts the 32-bit-mask ballot, shuffle and syncwarp primitives to the caller's 32-lane half of the wavefront. A shuffle from a lane that has already exited, or from past the end of its segment (32 lanes, or the width passed to `__shfl_down_sync`), returns zero instead of a stale register. `warp_reduce` no longer shifts past bit 31. `helper_math.h` skips the vector operators HIP already defines. `CollisionPair` has a trivial default constructor on ROCm so that it can be `__shared__`.
3. **Graph capture with ROCm Warp.** ROCm Warp's `wp.from_torch()` synchronizes PyTorch's current stream by default, which invalidates a graph capture in progress. During capture the synchronization is skipped; kernels captured into the same graph are already ordered by the stream.
4. **PyTorch without CUDA.** `is_cuda_graph_reset_available()` handles `torch.version.cuda` being `None`. Before the sync with `30843a4`, this commit also replaced `wp.torch.device_from_torch`, which Warp 1.13 no longer exposes; upstream now makes that change itself.
5. **Self-collision padding fix (upstream bug, affects NVIDIA too).** `collision_sphere_buffer` inflates the robot's spheres for world collision. The loader subtracts it from a copy of the self-collision padding so that self-collision sees the original sphere sizes, but then passed the unadjusted padding on. Any positive `collision_sphere_buffer` therefore also inflated self-collision and reported collisions between adjacent links in valid configurations.
6. **`wrap_ik_solutions_to_current_state`** (see Usage).
7. **`seed_ik_with_current_and_default_state`** (see Usage).
8. **Graph-capturable pose LM step.** ROCm builds of PyTorch cannot capture `torch.linalg.cholesky_ex`, `cholesky_solve`, `solve` or `inv` in a HIP graph, which made SDF pose detection with CUDA graphs fail. On ROCm, the 6×6 Cholesky factor in `solve_lm_step` is computed with elementwise operations and the system is solved with two triangular solves, which can be captured.
9. **Tests.** `curobo/tests/_src/curobolib/test_rocm_port.py` (ROCm only) checks HIPRTC compilation, launch and the disk cache; ballot, shuffle, `warp_reduce` and `block_reduce` on 64-lane wavefronts, including exited lanes; and Warp `from_torch` and the pose LM step inside a PyTorch graph capture. A regression test for the padding fix, tests for the options of commits 6 and 7, and unit tests for the joint wrapping are added next to upstream's tests.
10. **Distinct trajopt seeds** (`distinct_trajopt_seed_distance` and the two related options, see Usage), with unit tests for the seed selection and a planning test.
11. **Batch graph seeding fix (upstream bug, affects NVIDIA too).** `BatchMotionPlanner` passes the IK solutions of every problem in the batch to the graph planner, and the graph planner fails the whole query when any start or goal is infeasible. One unreachable target therefore left every problem in the batch without graph seeds. Only feasible start–goal pairs are now queried. Trajectory optimization from graph seeds also uses the settings the single-problem planner uses for them (three finetune attempts, dt scale 0.75) instead of those for unseeded attempts. A regression test is added. With aloha-agilex in RoboTwin the fix changes none of the expert's verdicts, on eight Hard tasks (640 seeds) or on the six clean tasks above (648 seeds). With piper the expert solves 2 of 10 `handover_block` seeds instead of 0.

## Limitations

- Tested on MI355X (gfx950) with the two software stacks listed under Results. After the upstream sync, only the test suite and the kinematics check were run, on MI300X (gfx942); the planning benchmark and RoboTwin were not rerun.
- With RoboTwin's piper robot, this port's trajectories are slower than v0.7.8's and the expert solves fewer seeds (see Results).
- The deprecated `pybind` backend is not ported.
- CUDA graph reset is not available on ROCm.
- ROCm Warp's `wp.tile_sum` returns wrong results for launches with fewer than four threads (see Test suite). In cuRobo this affects SDF pose alignment with three or fewer points.
- On ROCm, `torch.linalg` factorizations cannot be captured in HIP graphs. cuRobo's only use inside a graph is the pose LM step, which this port replaces; code of your own that you capture must avoid them too.
- Each 64-lane wavefront runs cuRobo's warp-level code as two independent 32-lane groups. The kernels have not been retuned for 64-lane wavefronts.
- ROCm Warp is a separate fork of Warp and trails upstream Warp: 1.13 here, against 1.18 in our B200 runs.

## License

Like upstream, this repository is released under the [Apache 2.0 license](LICENSE), which permits commercial use. New files carry AMD's copyright notice; NVIDIA's notices in upstream files are unchanged. The example robot assets are under their own licenses (Apache 2.0 and BSD 3-Clause), see [LICENSE_ASSETS](LICENSE_ASSETS).

## Citation

Please cite cuRoboV2:

```
@misc{curobo_v2,
      title={cuRoboV2: Dynamics-Aware Motion Generation with Depth-Fused Distance Fields for High-DoF Robots},
      author={Balakumar Sundaralingam and Adithyavairavan Murali and Stan Birchfield},
      year={2026},
      eprint={2603.05493},
      archivePrefix={arXiv},
      primaryClass={cs.RO}
}
```

---

*Upstream README (at `30843a4`, unchanged since v0.8.0) follows.*

# cuRobo

*CUDA Accelerated Robot Library*

**[Documentation](https://nvlabs.github.io/curobo) | [Paper](https://arxiv.org/abs/2603.05493)**

> [!NOTE]
> cuRoboV2 is a significant rewrite and the public API has changed from cuRobo v1.
> If you depend on the v1 API, pin to the [`v0.7.8`](https://github.com/NVlabs/curobo/tree/v0.7.8) tag.

cuRobo is a CUDA-accelerated library for robot motion generation. It provides GPU-parallel algorithms for forward/inverse kinematics, collision checking, trajectory optimization, geometric planning, and motion generation, scaling from single-arm manipulators to high-DoF humanoids.

Key capabilities:
- **Dynamics-aware trajectory optimization** with B-spline representation enforcing smoothness and torque limits
- **GPU-native ESDF perception** that generates dense signed distance fields from depth images, up to 10x faster than state-of-the-art
- **Scalable whole-body computation** including topology-aware kinematics, differentiable inverse dynamics, and map-reduce self-collision for high-DoF robots
- **Collision-free motion generation** combining IK, geometric planning, and trajectory optimization.

## Citation

If you found this work useful, please cite cuRoboV2,

```
@misc{curobo_v2,
      title={cuRoboV2: Dynamics-Aware Motion Generation with Depth-Fused Distance Fields for High-DoF Robots},
      author={Balakumar Sundaralingam and Adithyavairavan Murali and Stan Birchfield},
      year={2026},
      eprint={2603.05493},
      archivePrefix={arXiv},
      primaryClass={cs.RO}
}
```

## Contributing

Contributions are welcome. Bugs: [open an issue](https://github.com/NVlabs/curobo/issues). General usage questions: [GitHub Discussions](https://github.com/NVlabs/curobo/discussions). For pull requests, please read [`CONTRIBUTING.md`](CONTRIBUTING.md). All commits must include a DCO sign-off (`git commit -s`).

## License

cuRobo is released under the [Apache 2.0 license](LICENSE).

The example robot assets bundled in this repository are provided under their respective licenses. See [LICENSE_ASSETS](LICENSE_ASSETS) for details.

## Third-Party Software

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.