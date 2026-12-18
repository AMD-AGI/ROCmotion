<!-- SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# ROCmotion：cuRoboV2 的 AMD ROCm 移植

[English](README.md) | 中文

ROCmotion 把 [NVIDIA cuRoboV2](https://github.com/NVlabs/curobo) 移植到了支持 ROCm 的 AMD GPU 上。它基于 NVlabs/curobo `main` 分支的提交 `30843a4`（标签 `v0.8.0` 之后又有 28 个上游提交），保留了 cuRoboV2 的 API 和 Python 包名 `curobo`，所以为 cuRoboV2 写的代码不用修改就能在它上面运行。它的 pip 发行包名是 `rocmotion`，而不是上游的 `nvidia-curobo`；两者安装的都是 `curobo` 包，所以只能装其中一个。

它是上游提交 `30843a4` 的一个 fork，本移植的提交列在"改动内容"一节。本项目不是 NVIDIA 的项目，也不受 NVIDIA 支持。NVIDIA 和 CUDA 是 NVIDIA Corporation 的商标。

它与社区移植 [tomasthoresen/curobo](https://github.com/tomasthoresen/curobo) 无关，后者面向 Radeon 8060S（gfx1151）。本移植在 AMD Instinct MI355X（gfx950）上开发和验证，包括在 RoboTwin 2.0 中的端到端验证。

许可证和上游一样是 Apache 2.0，可以商用。移植中没有针对具体应用的代码。验证方式有三种：上游自带的测试套件；在同一规划负载上与 NVIDIA B200 对比；以及在 AMD Instinct MI355X 上跑 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 评测。

## 各部分跑在哪里

cuRoboV2 的计算分三类：
- **cuRobo 自己的 CUDA C++ kernel**：由默认的 `cuda_core` 后端在运行时编译，包括运动学、自碰撞、优化器与线搜索、轨迹与 B 样条、ESDF。
- **NVIDIA Warp kernel**：位姿与关节空间代价、场景碰撞、感知建图、插值。
- **PyTorch**。

在 ROCm 上：

| 组件 | ROCm 上的情况 |
|---|---|
| cuRobo kernel，`cuda_core` 后端（默认） | 运行时用 HIPRTC 编译，在 GPU 上运行，可以录进 HIP graph |
| cuRobo kernel，`pybind` 后端（已弃用，`CUROBO_USE_PYBIND=1`） | 未移植 |
| Warp kernel | 由 [ROCm Warp](https://github.com/ROCm/warp) 在 GPU 上运行，可以录进 HIP graph |
| CUDA graph（`use_cuda_graph=True`） | 使用 HIP graph |
| CUDA graph reset（`runtime.cuda_graph_reset`） | 不可用（需要 CUDA 12）。上游默认也是关闭的，所以默认行为和 NVIDIA 上一样。 |

和我们之前的 cuRobo v0.7.8 移植不同，这里没有任何 Warp kernel 退回到 CPU 上运行，因为 ROCm Warp 本身有 HIP 后端。

## 结果

**与上游 `30843a4` 同步之后。** 在 AMD Instinct MI300X（gfx942）上，使用 `rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.12_pytorch_release_2.10.0` 容器（PyTorch 2.10.0+rocm7.2.3，Python 3.12）、同一个 ROCm Warp 提交并装上 Pinocchio，172 个测试文件每个单独起一个进程运行：4040 个通过，2 个失败，10 个跳过。失败和跳过的用例就是下文"测试套件"中说明的那些。同步前的代码在同一个容器里运行，两个版本都有的测试，结果全部相同。上游重写了运动学 kernel，所以我们还在 8 到 128 个关节的串联链上，用 float64 参考实现做了核对：工具位姿、雅可比矩阵以及两者的梯度，相对误差都不超过 2e-6；超过 128 个关节时，反向传播会报错拒绝。本节其余结果都是在同步之前、基于 `v0.8.0` 的移植上测得的。

测试机器：AMD Instinct MI355X（gfx950），2 × AMD EPYC 9575F，Ubuntu 22.04，amdgpu 驱动 6.16.6。用了两套软件环境：

- **容器环境**（测试套件）：即"安装"一节中的容器。PyTorch 2.8.0+rocm7.2.2，Python 3.10，ROCm Warp 1.13.0（提交 `9d0b6cf6f`）。
- **RoboTwin 环境**（性能对比和 RoboTwin 评测）：Python 3.10.12，PyTorch 2.13.0+rocm7.1，HIPRTC 来自 ROCm 7.1。ROCm Warp 是同一个提交，但用 ROCm 7.2.2 编译。这正是"安装"一节说明的版本不一致的情况，所以在这套环境里，Warp 对 HIP 运行时版本的检查放宽到了接受任意 7.x 版本。

**测试套件。** 在容器环境里装上 Pinocchio（`pip install pin`，部分动力学测试的可选依赖）后，168 个测试文件每个单独起一个进程运行（`python -m pytest -o addopts="" <文件>`）：3981 个通过，2 个失败，10 个跳过。跳过的都是上游自己设定的：没装 usd-core（3 个），以及上游标记为跳过的 7 个测试。我们没有在单个 pytest 调用里一次跑完整个套件（上游默认会开 `-n 4` 个并行进程）。

两个失败都是 `test_wp_mesh_sdf_alignment.py` 里的边界用例，原因是 ROCm Warp 的一个 bug，不是本移植的问题：它们分别对 1 个点和 3 个点做归约。`wp.tile_sum` 由 block 里的线程 0–3 清零每个 wavefront 的标志位，所以当实际运行的线程少于 4 个（launch 的元素数少于 4）时，有的标志没有被清零，之前 kernel 留下的部分和就被加了进来。改成由线程 0 循环清零所有标志后问题消失，该文件的 13 个测试全部通过。用实际规模的点云做位姿检测不受影响。

**与 NVIDIA B200 的规划速度对比。** 两张卡跑的是同一个负载：RoboTwin 的脚本专家（scripted expert）在三个任务上运行，任务为 `beat_block_hammer`、`handover_mic`、`place_dual_shoes`，种子 0–9，配置 `demo_clean`。两边都给每次规划器调用计时，计时前后都做设备同步。`plan_path` 规划到一个位姿，`plan_batch` 一次规划到 10 个位姿。两边使用相同的 RoboTwin 提交和规划器配置。B200 上运行未经修改的上游 v0.8.0，Warp 1.18.0。MI355X 上运行 v0.8.0 加上前 4 个移植提交（即下文的第 1–4 项），因此两边求解的是同一批问题：成功率和调用次数都对得上。

| 中位数 | MI355X | B200 | MI355X / B200 |
|---|---|---|---|
| `plan_path`（161 / 160 次调用） | 59.7 ms（90 分位 82.2） | 43.8 ms（90 分位 143.4） | 1.36× |
| `plan_batch`，10 个位姿全部求解成功（31 次） | 67.1 ms | 52.6 ms | 1.28× |
| `plan_batch`，部分位姿失败（143 次） | 569 ms | 428 ms | 1.33× |
| 规划器构造（6 次） | 5.7 s | 4.3 s | 1.33× |
| 成功率，`plan_path` / `plan_batch` | 91.9% / 40.1% | 91.2% / 40.2% | |

两边各跑了两轮，表中是第二轮。MI355X 两轮相差不到 1%。B200 第一轮最多快 9%（`plan_path` 为 40.1 ms），按第一轮算，比值是 1.3–1.5×。MI355X 上慢的 `plan_path` 调用更少（90 分位更低），原因还没有进一步拆分分析。打开第 5–7 项（padding 修复和两个 IK 选项）后，在这个负载上 `plan_path` 成功率升到 99.2%，`plan_batch` 升到 65.9%，`plan_path` 耗时的中位数不变。

所有计时都是在机器上没有其他 ROCm 进程时测的。在这台机器上，同时运行的多个 ROCm 进程即使用的是不同的 GPU，也会互相拖慢数倍，所以并发情况下测到的时间不能拿来比较。

**RoboTwin。** RoboTwin 锁定的是 cuRobo v0.7.8。我们通过 RoboTwin 规划器封装里的一个小适配层（[`integrations/robotwin`](integrations/robotwin)）接入 cuRoboV2，使用第 1–7 项提交，第 6、7 项的两个 IK 选项都打开。第 8 项不影响规划，第 10 项的选项是关闭的，第 11 项是之后才加的（在这个机器人上它没有改变专家检查的任何判定，见"改动内容"）。RoboTwin 只在脚本专家能用 cuRobo 解出的种子上评测策略，所以哪些种子会被评测由规划器决定。公开发布的 Fast-WAM 策略用本移植在 Easy 上得分 91.2%（50 个任务 × 10 个 episode）；用我们的 v0.7.8 移植是 91.4%；作者报告的是 91.88%。500 个 episode 对应的标准误约 1.3 个百分点。

在 Hard（`demo_randomized`，场景杂乱）上，50 个任务中跑完了 48 个，得分 89.8%。`handover_block` 和 `place_cans_plasticbox` 触到了评测每个任务 3 小时的上限：评测在 CPU 上渲染，主机满载时它们和策略服务的连接超时，所以没有结果。在同样的 48 个任务上，v0.7.8 移植得分 89.6%（50 个任务上是 89.2%）；作者报告的是 50 个任务 91.78%。我们认为这个差距主要来自 RoboTwin，而不是规划器：2026 年 7 月，上游 RoboTwin 改写了 37 个任务的指令模板（提交 `41995f7` 和 `741ce3b`），而策略是在改写之前训练的。用旧模板在 v0.7.8 移植上重跑其中得分最低的 8 个任务，估算 Hard 总分提高约 1.5 个百分点；这些任务是按低分挑的，所以这个估算偏高。

第 10 项提交针对的是在 Hard 上发现的一个规划器差异。在 `pick_diverse_bottles` 上，官方专家能解出的种子，本移植的专家只解出了 68%（v0.7.8 移植是 96%）。原因是交给轨迹优化的 IK 解大量重复，失败后只能退到一个翻转了约 π 的机械臂构型。RoboTwin 的碰撞球区分不出这个构型和机械臂底座的碰撞，于是在仿真里机械臂卡在自己的底座上。打开 `distinct_trajopt_seed_distance=0.3` 和 `distinct_trajopt_seeds_nearest_first`（见"使用"一节）后：

- 专家和官方种子列表的一致率（两边同为通过或同为失败的种子比例），在 8 个 Hard 任务（每个 80 个种子）上从 91.7% 升到 92.7%；在 `pick_diverse_bottles` 上从 88.7% 升到 97.5%，与 v0.7.8 移植相同。
- 在一致率最低的 6 个 clean 任务上，从 80.1% 变为 79.0%，但单个任务最多变化 12 个百分点（有升有降），因为换一条轨迹会改变整个 episode 后面的过程。打开这个选项的两轮分别是 78.9% 和 79.0%，在空闲机器上不打开的两轮都是 80.1%。更早一轮不打开的结果是 77.9%：那一轮和其他评测同时运行，而适配层在一次规划的重试超过 10 秒（墙钟时间）后就会停止，所以机器负载会改变判定。
- 打开后在 Hard 上重新评测 `pick_diverse_bottles`：选出的 10 个评测种子里有 9 个和 v0.7.8 移植相同（不打开时是 8 个），得分 50%，和不打开时一样（v0.7.8 移植是 70%；都只有 10 个 episode，这些分数只差几个 episode）。

**RoboTwin 的其他机器人。** 上面的评测用的是 RoboTwin 默认的机器人 aloha-agilex。我们还用 RoboTwin 自带的另外 4 种机器人（每种都是左右各一台单臂），以及 franka-panda 和 ur5-wsg 各当一只手臂的组合，跑了脚本专家：任务为 `beat_block_hammer` 和 `handover_block`，种子 0–9，配置 `demo_clean`。下表是专家能解出的种子数，格式为 v0.7.8 移植 / 本移植（含第 11 项）：

| 机器人 | `beat_block_hammer` | `handover_block` |
|---|---|---|
| franka-panda | 10 / 10 | 0 / 0 |
| ARX-X5 | 9 / 10 | 9 / 7 |
| ur5-wsg | 9 / 8 | 0 / 0 |
| franka-panda + ur5-wsg | 9 / 10 | 0 / 0 |
| piper | 4 / 0 | 3 / 2 |

只有 10 个种子时，相差一两个属于重复运行之间的正常波动。两边都是 0 的，说明这个任务在该机器人上本来就做不成。piper 是例外：路径几乎相同的情况下，cuRoboV2 的轨迹时长比 v0.7.8 长 15%–45%，而 RoboTwin 的 piper 任务对动作时长很敏感。把 v0.7.8 移植的轨迹放慢到 1.4 倍，`beat_block_hammer` 从 4 个降到 2 个；把本移植的轨迹加快到 0.75 倍时长，从 0 个升到 4 个。我们没有修改轨迹时长。用于其他机器人时还要注意两点：cuRoboV2 要求 `cspace` 里每个逐关节列表的长度与关节数一致，而 RoboTwin 的 ARX-X5 和 piper 配置多写了一个值，v0.7.8 会忽略它；左右用两种不同机器人时，RoboTwin 在 fork 出的子进程里运行规划器，v0.7.8 移植只有改用 `spawn` 启动方式才能这样运行。

## 安装

要求：ROCm 支持的 AMD GPU；带 HIPRTC 的 ROCm；ROCm 版 PyTorch；以及用和 PyTorch 相同 ROCm 版本编译的 ROCm Warp。测试过 gfx950（MI355X），与上游同步后又在 gfx942（MI300X）上测试过。cuRobo 的 kernel 会针对 PyTorch 报告的 GPU 编译，所以 cuRobo 本身不需要指定架构；Warp 的原生库则按 `build_lib.py` 参数里给的架构编译。

下面就是产出测试结果时实际执行的步骤，在一个全新的 `rocm/pytorch:rocm7.2.2_ubuntu22.04_py3.10_pytorch_release_2.8.0` 容器里进行（PyTorch 2.8.0+rocm7.2.2，Python 3.10），大约需要 5 分钟。

```bash
docker run -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16g \
    rocm/pytorch:rocm7.2.2_ubuntu22.04_py3.10_pytorch_release_2.8.0

# ROCm Warp（PyPI 上的 warp-lang wheel 只支持 CUDA）
git clone -b amd-integration https://github.com/ROCm/warp.git && cd warp
git checkout 9d0b6cf6f   # 本移植测试时用的提交
python build_lib.py --hip-arch=gfx950 --no-use-libmathdx --hipcc-options="-Xarch_device -fno-inline"
pip install .
cd ..

# ROCmotion（ROCm 版 cuRoboV2）
git clone https://github.com/AMD-AGI/ROCmotion.git && cd ROCmotion
pip install -e ".[dev]"
python -m pytest -o addopts="" curobo/tests/_src/curobolib/test_rocm_port.py
```

说明：

- 先装 ROCm Warp，再装 cuRobo。这样 pip 会认为 cuRobo 对 `warp-lang` 的依赖已经满足，不会替换掉 ROCm Warp。
- `-Xarch_device -fno-inline` 能让 Warp 原生库的设备端编译很快完成。不加这个参数时，用 ROCm 7.2.2 编译 `reduce.cu`，15 分钟都没编完。这个参数只影响 Warp 预编译的原生代码，不影响 Warp 和 cuRobo 在运行时编译的 kernel。
- 如果 PyTorch 加载的 HIP 运行时比编译 Warp 用的 ROCm 版本旧，即使主版本相同，ROCm Warp 也会禁用 GPU：它会提示驱动版本太旧，然后只在 CPU 上运行。所以请用和 PyTorch 相同的 ROCm 版本编译 Warp。
- 不需要 `--no-build-isolation`：只要不设 `CUROBO_USE_PYBIND=1`，安装时不会编译任何东西。

## 使用

API 和上游完全一样，见 [cuRobo 文档](https://nvlabs.github.io/curobo)。在 ROCm 版 PyTorch 上（`torch.version.hip` 不为空）会自动走 HIP 代码路径；在 NVIDIA GPU 上这些代码路径都不会生效，行为和上游 `30843a4` 一致。

- **kernel 编译。** 每个 kernel 第一次用到时由 HIPRTC 编译。HIPRTC 比 NVRTC 慢，所以编译出的代码对象会缓存到磁盘：设置了 `$CUROBO_HIP_KERNEL_CACHE` 就放在那里，否则放在 `~/.cache/curobo/hip`。以 Franka 运动规划器为例，第一次运行编译了 10 个代码对象，构造加 `warmup()` 用时 13.1 秒；缓存命中时是 9.4 秒。缓存键包含 kernel 源码、编译参数、GPU 架构和 HIP 版本，因此不会误用过期的缓存。
- **HIP graph** 的用法和上游的 CUDA graph 一样。v0.7.8 移植需要设置的 `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`，在上面这套环境里不需要。"结果"一节中的性能对比和 RoboTwin 评测是设了这个变量跑的。
- 计时前先调用 `warmup()` 预热，上游也是这样建议的。

下面这些规划器选项是为 RoboTwin 加的，但本身是通用的，默认关闭：

| `MotionPlannerCfg` 选项 | 作用 |
|---|---|
| `wrap_ik_solutions_to_current_state` | 关节限位跨度超过 2π 的关节（连续关节、±2π 的机械臂）对同一个末端位姿有多个 IK 解。IK 不考虑当前状态，所以经常返回一个和当前状态差好几圈的解，轨迹优化随后会规划出一个大幅转动的轨迹，位置控制的机械臂跟踪这种轨迹的误差较大。打开这个选项后，在轨迹优化和图搜索播种之前，会把 IK 解换成与当前状态最近的 2π 等价解。 |
| `seed_ik_with_current_and_default_state` | IK 种子是随机的。如果目标落在一个狭窄的无碰撞区域里，比如把折叠的机械臂收回默认位姿，所有随机种子都可能找不到解。打开这个选项后，当前状态和默认关节位置会作为前两个 IK 种子加入。 |
| `distinct_trajopt_seed_distance`、`distinct_trajopt_seeds_nearest_first`、`distinct_trajopt_seed_attempt` | 很多 IK 种子会收敛到同一个构型，所以排名靠前、交给轨迹优化的 IK 解常常是同一个解的重复，其他 IK 分支反而被漏掉。这个解失败后，轨迹优化只能用一个离得很远的解，比如翻转了约 π 的机械臂构型。设置 `distinct_trajopt_seed_distance` > 0 后，会取回全部 IK 解，并从成功的解里挑出在关节空间中两两距离（L2，弧度）不小于该值的解，作为轨迹优化的种子；挑选顺序默认按 IK 排名，打开 `distinct_trajopt_seeds_nearest_first` 后按离当前状态由近到远。`distinct_trajopt_seed_attempt` 指定从第几次规划尝试（从 0 开始）起使用这些种子。 |

## 改动内容

上游 `30843a4` 之上的提交：

1. **用 HIPRTC 编译和启动运行时 kernel。** `hip_core.py` 实现了 `cuda_core` 后端用到的那部分 `cuda.core` 和 `cuda.bindings.runtime` 接口，底层是 HIPRTC 和 `hipModuleLaunchKernel`，并且使用 PyTorch 已加载的 HIP 运行时，因此 stream 和 graph 录制都与 PyTorch 共享。`_api.py` 根据 PyTorch 的构建类型选择 `cuda.core` 或 HIP 实现。`kernel_cache.py` 使用 gfx 架构名，并在 HIP 上跳过 NVRTC 头文件查找。
2. **适配 64 线程的 wavefront。** cuRobo 的 kernel 默认 warp 是 32 线程：全掩码写成 `0xffffffff`，用 `threadIdx.x % 32` 取 lane，32 位 ballot 结果交给 `__brev` / `__ffs`。CDNA 的 wavefront 是 64 线程，所以 `rocm_warp_compat.h` 把带 32 位掩码的 ballot、shuffle 和 syncwarp 限制在调用者所在的 32 线程半区内。如果 shuffle 的源 lane 已经退出，或者超出了所在的段（32 线程，或传给 `__shfl_down_sync` 的宽度），返回 0，而不是寄存器里的残留值。`warp_reduce` 不再做超过第 31 位的移位。`helper_math.h` 跳过 HIP 已经定义的向量运算符。`CollisionPair` 在 ROCm 上使用平凡默认构造函数，这样才能声明为 `__shared__`。
3. **兼容 ROCm Warp 的 graph 录制。** ROCm Warp 的 `wp.from_torch()` 默认会同步 PyTorch 当前的 stream，这会让正在进行的 graph 录制失效。现在录制期间会跳过这次同步；录进同一个 graph 的 kernel 本来就由 stream 保证顺序。
4. **兼容不带 CUDA 的 PyTorch。** `is_cuda_graph_reset_available()` 能处理 `torch.version.cuda` 为 `None` 的情况。与 `30843a4` 同步之前，这个提交还用 `wp.device_from_torch` 替换了 Warp 1.13 中已经不存在的 `wp.torch.device_from_torch`；现在上游自己做了这项修改。
5. **自碰撞 padding 修复（上游 bug，NVIDIA 上同样存在）。** `collision_sphere_buffer` 用于在世界碰撞检测中放大机器人的碰撞球。loader 会在自碰撞 padding 的副本里减掉这个值，让自碰撞看到的仍是原始球大小，但随后传下去的却是没减过的 padding。结果是只要 `collision_sphere_buffer` 为正，自碰撞的球也会被放大，在合法构型下误报相邻连杆碰撞。
6. **`wrap_ik_solutions_to_current_state`**（见"使用"一节）。
7. **`seed_ik_with_current_and_default_state`**（见"使用"一节）。
8. **可录进 graph 的位姿 LM 求解。** ROCm 版 PyTorch 不能把 `torch.linalg.cholesky_ex`、`cholesky_solve`、`solve` 和 `inv` 录进 HIP graph，导致开启 CUDA graph 的 SDF 位姿检测失败。现在在 ROCm 上，`solve_lm_step` 里 6×6 矩阵的 Cholesky 分解改用逐元素运算完成，再用两次三角求解得到结果，这些操作都能录进 graph。
9. **测试。** `curobo/tests/_src/curobolib/test_rocm_port.py`（仅在 ROCm 上运行）检查三方面：HIPRTC 编译、启动和磁盘缓存；64 线程 wavefront 上的 ballot、shuffle、`warp_reduce` 和 `block_reduce`，包括有 lane 提前退出的情况；以及在 PyTorch graph 录制期间调用 Warp 的 `from_torch` 和做位姿 LM 求解。另外，在上游测试旁边加了 padding 修复的回归测试、第 6、7 项两个选项的测试，以及关节回绕的单元测试。
10. **互不重复的轨迹优化种子**（`distinct_trajopt_seed_distance` 及两个相关选项，见"使用"一节），附带种子挑选的单元测试和一个规划测试。
11. **批量规划的图搜索播种修复（上游 bug，NVIDIA 上同样存在）。** `BatchMotionPlanner` 会把整批所有问题的 IK 解都交给图搜索规划器，而图搜索规划器只要发现任何一个起点或终点不可行，就让整次查询失败。结果是一批里只要有一个目标够不着，所有问题都拿不到图搜索的初始轨迹。现在只查询起点和终点都可行的那些问题。另外，用图搜索初始轨迹做轨迹优化时，改用单目标规划器在这种情况下的设置（3 次微调，dt 缩放 0.75），而不是无初始轨迹时的设置。附带一个回归测试。在 RoboTwin 中用 aloha-agilex 时，这个修复没有改变专家检查的任何判定：8 个 Hard 任务（640 个种子）和上面 6 个 clean 任务（648 个种子）都是如此。用 piper 时，`handover_block` 的 10 个种子里专家能解出 2 个，修复前是 0 个。

## 局限

- 在 MI355X（gfx950）上用"结果"一节列出的两套软件环境测试过。与上游同步后，只在 MI300X（gfx942）上跑了测试套件和运动学核对，没有重新做规划性能对比和 RoboTwin 评测。
- 在 RoboTwin 的 piper 机器人上，本移植的轨迹比 v0.7.8 慢，专家能解出的种子更少（见"结果"一节）。
- 已弃用的 `pybind` 后端没有移植。
- ROCm 上不能用 CUDA graph reset。
- ROCm Warp 的 `wp.tile_sum` 在 launch 线程数少于 4 时结果错误（见"测试套件"）。在 cuRobo 里，这只影响点数不超过 3 的 SDF 位姿对齐。
- 在 ROCm 上，`torch.linalg` 的矩阵分解不能录进 HIP graph。cuRobo 在 graph 里只有位姿 LM 求解用到它，本移植已经替换；你自己要录进 graph 的代码也需要避开这些操作。
- 每个 64 线程的 wavefront 把 cuRobo 的 warp 级代码当成两个独立的 32 线程组来跑，kernel 没有针对 64 线程 wavefront 重新调优。
- ROCm Warp 是 Warp 的独立分支，版本落后于上游 Warp：这里是 1.13，我们在 B200 上用的是 1.18。

## 许可证

和上游一样，本仓库以 [Apache 2.0 许可证](LICENSE) 发布，允许商用。新增文件带有 AMD 的版权声明；上游文件中 NVIDIA 的版权声明保持不变。示例机器人资源文件各有自己的许可证（Apache 2.0 和 BSD 3-Clause），见 [LICENSE_ASSETS](LICENSE_ASSETS)。

## 引用

请引用 cuRoboV2：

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

上游 cuRobo 的介绍见英文 [README](README.md) 末尾。
