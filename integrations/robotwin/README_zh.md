[English](README.md) | **中文**

# 在 RoboTwin 中使用 ROCmotion

[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 的脚本专家用 cuRobo v0.7.8 规划动作。这里的文件让它改用 ROCmotion（基于 cuRoboV2 v0.8.0 的 ROCm 移植），通过一个环境变量切换。[主 README](../../README_zh.md) 中所有 RoboTwin 结果都是用这些文件跑出来的。

- `planner_curobo_v2.py`：`CuroboV2Planner`，可直接替换 RoboTwin 的 `CuroboPlanner`，`plan_path`、`plan_batch` 和 `plan_grippers` 接口相同。加载时把 RoboTwin 的 v0.7 机器人 yml 转换成 cuRoboV2 的机器人配置。
- `robotwin.patch`：对 RoboTwin 的 `envs/robot/planner.py` 和 `envs/robot/robot.py` 的修改。设置 `ROBOTWIN_CUROBO_V2=1` 时，`CuroboPlanner` 就是 `CuroboV2Planner`，并且两个规划器的随机种子在每个 episode 开始时重置（RoboTwin 对子进程中运行的规划器本来就这样做）。不设置时，RoboTwin 的行为不变。

## 安装

补丁基于 RoboTwin 提交 `ea8b211`。

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
git checkout ea8b211
git apply <本仓库>/integrations/robotwin/robotwin.patch
cp <本仓库>/integrations/robotwin/planner_curobo_v2.py envs/robot/
```

按主 README"安装"一节把本移植装进 RoboTwin 的 Python 环境，代替 RoboTwin 安装脚本装的 cuRobo v0.7.8，其余部分按 RoboTwin 的文档安装。

## 使用

在任何 RoboTwin 命令前设置 `ROBOTWIN_CUROBO_V2=1`，例如：

```bash
env ROBOTWIN_CUROBO_V2=1 bash collect_data.sh beat_block_hammer demo_clean 0
```

每次规划最多重试 10 次，每次是一次 cuRoboV2 规划尝试，从第 4 次起用图搜索提供初始轨迹，这沿用了 RoboTwin 调参时所用的 cuRobo v0.7 规划默认值。重试超过 10 秒（墙钟时间）后停止，所以在负载很高的机器上，有些在空闲机器上能成功的种子可能会失败。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `ROBOTWIN_CUROBO_V2` | `0` | `1` 表示用 cuRoboV2 规划。 |
| `ROBOTWIN_CUROBO_V2_TRAJOPT_SEEDS` | `4` | 每次规划尝试的轨迹优化种子数。 |
| `ROBOTWIN_CUROBO_V2_IK_SEEDS` | `32` | 每次规划尝试的 IK 种子数。 |
| `ROBOTWIN_CUROBO_V2_IK_OPTIONS` | `1` | 打开 `wrap_ik_solutions_to_current_state` 和 `seed_ik_with_current_and_default_state`（见主 README"使用"一节）。设为 `0` 则不使用，用于搭配上游 cuRoboV2 运行。 |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS` | `0` | `distinct_trajopt_seed_distance`，`0` 表示关闭。 |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_NEAREST` | `0` | `1` 打开 `distinct_trajopt_seeds_nearest_first`。 |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_ATTEMPT` | `0` | 从第几次重试（从 0 开始）起使用互不重复的种子。 |
| `ROBOTWIN_CUROBO_V2_PLAN_TIMEOUT` | `10` | 重试多少秒（墙钟时间）后停止。 |
| `ROBOTWIN_CUROBO_V2_GRAPH` | `1` | `0` 关闭 CUDA/HIP graph。 |
| `ROBOTWIN_CUROBO_V2_PARTICLE` | `0` | `1` 在 L-BFGS 之前先跑基于粒子的轨迹优化。 |
| `ROBOTWIN_ALOHA_YAW_PATCH` | `1` | `0` 去掉 RoboTwin 自提交 `c4fe7c9` 起对 aloha-agilex 目标施加的偏航（左臂 -0.02 rad，右臂 -0.01 rad）。公开的 `clean_50` 示范数据是在这个提交之前采集的。 |

主 README 中的 RoboTwin 结果都使用上面的默认值，只有注明的地方打开了互不重复种子的选项。

## 其他机器人

要使用 RoboTwin 的其他机器人，复制 `env_cfg/task_config/demo_clean.yml` 并修改其中的 `embodiment` 一行。单臂机器人要用三项的写法，第三项是两只手臂之间的距离（米）：

```yaml
embodiment: [franka-panda, franka-panda, 0.8]   # 也可以是 [ur5-wsg, ur5-wsg, 0.8]
embodiment: [ARX-X5, ARX-X5, 0.6]               # 也可以是 [piper, piper, 0.6]
embodiment: [franka-panda, ur5-wsg, 0.8]        # 左右用两种不同的机器人
```

只有一项的写法（如 `[franka-panda]`）会被当作双臂机器人。RoboTwin 的 ARX-X5 和 piper 配置在每个逐关节的 `cspace` 条目里多写了一个值，cuRoboV2 会拒绝这样的配置，`CuroboV2Planner` 会把多出的值去掉。专家在这些机器人上的表现见主 README"结果"一节。

## 许可证

`planner_curobo_v2.py` 和 `robotwin.patch` 含有来自 RoboTwin 的代码，使用 RoboTwin 的 MIT 许可证（[`LICENSE_RoboTwin`](LICENSE_RoboTwin)）。
