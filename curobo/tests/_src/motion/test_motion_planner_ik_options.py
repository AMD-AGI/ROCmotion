# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for the optional IK seeding and wrapping in MotionPlanner."""

# Standard Library
import math

# Third Party
import pytest
import torch

# CuRobo
from curobo._src.motion.motion_planner import MotionPlanner
from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _planner(robot, **options):
    config = MotionPlannerCfg.create(
        robot=robot,
        device_cfg=DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32),
        num_ik_seeds=16,
        num_trajopt_seeds=2,
        use_cuda_graph=False,
        **options,
    )
    return MotionPlanner(config)


def _state(planner, position):
    return JointState.from_position(position.view(1, -1), joint_names=planner.joint_names)


@pytest.fixture(scope="module")
def seeded_planner():
    return _planner("franka.yml", seed_ik_with_current_and_default_state=True)


@pytest.fixture(scope="module")
def wrapping_planner():
    return _planner("ur10e.yml", wrap_ik_solutions_to_current_state=True)


def test_options_default_off():
    config = MotionPlannerCfg.create(robot="franka.yml", use_cuda_graph=False)
    assert config.seed_ik_with_current_and_default_state is False
    assert config.wrap_ik_solutions_to_current_state is False
    assert config.distinct_trajopt_seed_distance == 0.0
    assert config.distinct_trajopt_seeds_nearest_first is False


def test_ik_seeds_are_current_and_default_state(seeded_planner):
    default = seeded_planner.default_joint_state.position.view(-1)
    current = default + 0.3
    seeds = seeded_planner._ik_seed_config(_state(seeded_planner, current))
    assert seeds.shape == (1, 2, default.shape[0])
    assert torch.allclose(seeds[0, 0], current)
    assert torch.allclose(seeds[0, 1], default)


def test_plan_back_to_default_pose(seeded_planner):
    default_state = _state(seeded_planner, seeded_planner.default_joint_state.position.view(-1))
    tool_frames = seeded_planner.trajopt_solver.kinematics.tool_frames
    goal = seeded_planner.compute_kinematics(default_state).tool_poses.as_goal(tool_frames)
    start = default_state.position.view(-1).clone()
    start[0] += 0.5
    start[3] += 0.3
    result = seeded_planner.plan_pose(
        current_state=_state(seeded_planner, start), goal_tool_poses=goal, max_attempts=1
    )
    assert result is not None and bool(result.success.any())


def test_ik_solution_wrapped_to_current_state(wrapping_planner):
    lower, upper = wrapping_planner.kinematics.get_joint_limits().position
    wide = torch.nonzero(upper - lower > 2 * math.pi).view(-1)
    assert wide.numel() > 0
    joint = int(wide[0])

    current = wrapping_planner.default_joint_state.position.view(-1).clone()
    current[joint] = lower[joint] + 0.5
    solution = current.clone()
    solution[joint] += 2 * math.pi
    assert solution[joint] < upper[joint]

    wrapped = wrapping_planner._wrap_ik_solution(
        solution.view(1, 1, -1), _state(wrapping_planner, current)
    )
    assert torch.allclose(wrapped.view(-1), current, atol=1e-5)


def test_plan_with_distinct_trajopt_seeds():
    planner = _planner(
        "franka.yml",
        distinct_trajopt_seed_distance=0.3,
        distinct_trajopt_seeds_nearest_first=True,
    )
    assert planner._ik_return_seeds(0) == planner.ik_solver.config.num_seeds
    planner.config.distinct_trajopt_seed_attempt = 1
    assert planner._ik_return_seeds(0) == planner.trajopt_solver.config.num_seeds
    assert planner._ik_return_seeds(1) == planner.ik_solver.config.num_seeds
    planner.config.distinct_trajopt_seed_attempt = 0
    default_state = _state(planner, planner.default_joint_state.position.view(-1))
    tool_frames = planner.trajopt_solver.kinematics.tool_frames
    goal = planner.compute_kinematics(default_state).tool_poses.as_goal(tool_frames)
    start = default_state.position.view(-1).clone()
    start[0] += 0.5
    result = planner.plan_pose(
        current_state=_state(planner, start), goal_tool_poses=goal, max_attempts=2
    )
    assert result is not None and bool(result.success.any())


def test_ik_solution_unchanged_when_wrapping_disabled(seeded_planner):
    current = seeded_planner.default_joint_state.position.view(-1)
    solution = (current + 0.1).view(1, 1, -1)
    assert seeded_planner._wrap_ik_solution(solution, _state(seeded_planner, current)) is solution
