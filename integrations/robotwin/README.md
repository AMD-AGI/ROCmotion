**English** | [中文](README_zh.md)

# RoboTwin with ROCmotion

[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) plans its scripted expert's motions with cuRobo v0.7.8. These files let it plan with ROCmotion (cuRoboV2 v0.8.0 on ROCm) instead, selected by an environment variable. All RoboTwin results in the [main README](../../README.md) were produced with them.

- `planner_curobo_v2.py`: `CuroboV2Planner`, a drop-in for RoboTwin's `CuroboPlanner` with the same `plan_path`, `plan_batch` and `plan_grippers` interface. It converts RoboTwin's v0.7 robot ymls to cuRoboV2 robot configs when loading them.
- `robotwin.patch`: changes to RoboTwin's `envs/robot/planner.py` and `envs/robot/robot.py`. With `ROBOTWIN_CUROBO_V2=1`, `CuroboPlanner` is `CuroboV2Planner`, and both planners' random seeds are reset at the start of every episode, as RoboTwin already does for planners running in subprocesses. Without it, RoboTwin behaves as before.

## Setup

The patch is against RoboTwin commit `ea8b211`.

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
git checkout ea8b211
git apply <this repository>/integrations/robotwin/robotwin.patch
cp <this repository>/integrations/robotwin/planner_curobo_v2.py envs/robot/
```

Install this port into RoboTwin's Python environment as described in the main README's Install section, in place of the cuRobo v0.7.8 that RoboTwin's install script installs, then set up the rest of RoboTwin as its documentation describes.

## Usage

Set `ROBOTWIN_CUROBO_V2=1` for any RoboTwin command, for example:

```bash
env ROBOTWIN_CUROBO_V2=1 bash collect_data.sh beat_block_hammer demo_clean 0
```

Every plan is retried up to 10 times with a single cuRoboV2 planning attempt each, graph-seeded from the fourth attempt on, following the cuRobo v0.7 planning defaults RoboTwin was tuned with. Retrying stops after 10 seconds of wall-clock time, so on a heavily loaded machine some seeds can fail that succeed on an idle one.

| Variable | Default | Effect |
|---|---|---|
| `ROBOTWIN_CUROBO_V2` | `0` | `1` plans with cuRoboV2. |
| `ROBOTWIN_CUROBO_V2_TRAJOPT_SEEDS` | `4` | Trajectory optimization seeds per planning attempt. |
| `ROBOTWIN_CUROBO_V2_IK_SEEDS` | `32` | IK seeds per planning attempt. |
| `ROBOTWIN_CUROBO_V2_IK_OPTIONS` | `1` | Turns on `wrap_ik_solutions_to_current_state` and `seed_ik_with_current_and_default_state` (see Usage in the main README). `0` leaves them out, for running with upstream cuRoboV2. |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS` | `0` | `distinct_trajopt_seed_distance`; `0` is off. |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_NEAREST` | `0` | `1` turns on `distinct_trajopt_seeds_nearest_first`. |
| `ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_ATTEMPT` | `0` | First retry (0-based) that uses distinct seeds. |
| `ROBOTWIN_CUROBO_V2_PLAN_TIMEOUT` | `10` | Seconds of wall-clock time after which retrying stops. |
| `ROBOTWIN_CUROBO_V2_GRAPH` | `1` | `0` turns off CUDA/HIP graphs. |
| `ROBOTWIN_CUROBO_V2_PARTICLE` | `0` | `1` runs particle-based trajectory optimization before L-BFGS. |
| `ROBOTWIN_ALOHA_YAW_PATCH` | `1` | `0` removes the yaw of -0.02 rad (left arm) and -0.01 rad (right arm) that RoboTwin applies to aloha-agilex targets since commit `c4fe7c9`. The released `clean_50` demonstrations were collected before that commit. |

The main README's RoboTwin results used the defaults above, except that the distinct-seeds options were set where stated.

## Other robots

To use another of RoboTwin's robots, copy `env_cfg/task_config/demo_clean.yml` and change its `embodiment` line. A single-arm robot needs the three-item form, with the distance between the two arms in meters:

```yaml
embodiment: [franka-panda, franka-panda, 0.8]   # also [ur5-wsg, ur5-wsg, 0.8]
embodiment: [ARX-X5, ARX-X5, 0.6]               # also [piper, piper, 0.6]
embodiment: [franka-panda, ur5-wsg, 0.8]        # two different robots
```

A one-item list such as `[franka-panda]` is read as a dual-arm robot. `CuroboV2Planner` drops the extra value that RoboTwin's ARX-X5 and piper configs list in each per-joint `cspace` entry, which cuRoboV2 would reject. See Results in the main README for how the expert does with these robots.

## License

`planner_curobo_v2.py` and `robotwin.patch` contain code from RoboTwin and are under RoboTwin's MIT License ([`LICENSE_RoboTwin`](LICENSE_RoboTwin)).
