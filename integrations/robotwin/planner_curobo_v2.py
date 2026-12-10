# SPDX-License-Identifier: MIT
# Adapted from envs/robot/planner.py of RoboTwin (https://github.com/RoboTwin-Platform/RoboTwin),
# Copyright (c) 2025 Tianxing Chen, MIT License (see LICENSE_RoboTwin).
import contextlib
import functools
import os
import random
import time

import numpy as np
import torch
import transforms3d as t3d
import yaml

from curobo._src.cost.cost_pose_metric import PoseCostMetric
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.batch_motion_planner import BatchMotionPlanner
from curobo.types import GoalToolPose, JointState, Pose

import envs._GLOBAL_CONFIGS as CONFIGS

_V1_ONLY_KINEMATICS_KEYS = (
    "use_usd_kinematics",
    "usd_path",
    "usd_robot_root",
    "isaac_usd_path",
    "usd_flip_joints",
    "usd_flip_joint_limits",
)

_GRAPH_FROM_ATTEMPT = 3
_PLAN_TIMEOUT_S = float(os.environ.get("ROBOTWIN_CUROBO_V2_PLAN_TIMEOUT", "10"))
# ROBOTWIN_CUROBO_V2_IK_OPTIONS=0 leaves out IK options that upstream cuRoboV2
# (NVlabs/curobo 4ea7736) does not have.
_IK_OPTIONS = (
    dict(wrap_ik_solutions_to_current_state=True, seed_ik_with_current_and_default_state=True)
    if os.environ.get("ROBOTWIN_CUROBO_V2_IK_OPTIONS", "1") == "1" else {}
)
# Minimum joint-space distance between the IK solutions that seed trajopt; 0 disables.
# Distinct seeds are used from planning attempt _DISTINCT_FROM_ATTEMPT of _plan_attempts on.
_DISTINCT_SEED_DISTANCE = float(os.environ.get("ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS", "0"))
_DISTINCT_FROM_ATTEMPT = int(os.environ.get("ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_ATTEMPT", "0"))
if _DISTINCT_SEED_DISTANCE > 0:
    _IK_OPTIONS["distinct_trajopt_seed_distance"] = _DISTINCT_SEED_DISTANCE
    _IK_OPTIONS["distinct_trajopt_seeds_nearest_first"] = (
        os.environ.get("ROBOTWIN_CUROBO_V2_DISTINCT_SEEDS_NEAREST", "0") == "1")


def load_v2_robot_cfg(yml_path):
    """Read a cuRobo v0.7 robot yml and return the equivalent cuRoboV2 robot dict."""
    with open(yml_path, "r") as f:
        data = yaml.safe_load(f)
    kinematics = dict(data["robot_cfg"]["kinematics"])
    for key in _V1_ONLY_KINEMATICS_KEYS:
        kinematics.pop(key, None)
    if kinematics.get("extra_links") is None:
        kinematics.pop("extra_links", None)
    kinematics["tool_frames"] = [kinematics.pop("ee_link")]
    cspace = dict(kinematics["cspace"])
    cspace["default_joint_position"] = cspace.pop("retract_config")
    # The ARX-X5 and piper ymls list one more value per joint than joint_names. v0.7
    # indexes these lists by joint and ignores the extra value; cuRoboV2 rejects them.
    num_joints = len(cspace["joint_names"])
    for key, value in cspace.items():
        if key != "joint_names" and isinstance(value, list) and len(value) > num_joints:
            cspace[key] = value[:num_joints]
    kinematics["cspace"] = cspace
    kinematics["format_version"] = 2.0
    return {"robot_cfg": {"kinematics": kinematics}}


@contextlib.contextmanager
def _global_rng_preserved():
    # cuRoboV2's graph planner reset_seed() reseeds the global numpy and random
    # generators, which RoboTwin draws every episode's scene from.
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _keeps_global_rng(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _global_rng_preserved():
            return fn(*args, **kwargs)

    return wrapper


def _trans_from_world_to_base(base_pose, target_pose):
    base_p, base_q = base_pose[0:3], base_pose[3:]
    target_p, target_q = target_pose[0:3], target_pose[3:]
    wRb = t3d.quaternions.quat2mat(base_q)
    wRt = t3d.quaternions.quat2mat(target_q)
    return wRb.T @ (target_p - base_p), t3d.quaternions.mat2quat(wRb.T @ wRt)


class CuroboV2Planner:
    """cuRoboV2 drop-in for the v0.7 CuroboPlanner in envs/robot/planner.py."""

    @_keeps_global_rng
    def __init__(
        self,
        robot_origion_pose,
        active_joints_name,
        all_joints,
        yml_path=None,
    ):
        if yml_path is None:
            raise ValueError("[planner_curobo_v2.py]: CuroboV2Planner yml_path is None!")
        self.yml_path = yml_path
        self.robot_origion_pose = robot_origion_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        with open(self.yml_path, "r") as f:
            self.frame_bias = yaml.safe_load(f)["planner"]["frame_bias"]

        scene_model = {
            "cuboid": {
                "table": {
                    "dims": [0.7, 2, 0.04],
                    "pose": [
                        self.robot_origion_pose.p[1],
                        0.0,
                        0.74 - self.robot_origion_pose.p[2],
                        1,
                        0,
                        0,
                        0.0,
                    ],
                },
            }
        }
        robot_cfg = load_v2_robot_cfg(self.yml_path)
        use_cuda_graph = os.environ.get("ROBOTWIN_CUROBO_V2_GRAPH", "1") == "1"
        num_trajopt_seeds = int(os.environ.get("ROBOTWIN_CUROBO_V2_TRAJOPT_SEEDS", "4"))
        num_ik_seeds = int(os.environ.get("ROBOTWIN_CUROBO_V2_IK_SEEDS", "32"))
        trajopt_optimizer_configs = ["trajopt/lbfgs_bspline_trajopt.yml"]
        if os.environ.get("ROBOTWIN_CUROBO_V2_PARTICLE", "0") == "1":
            trajopt_optimizer_configs.insert(0, "trajopt/particle_trajopt.yml")

        config = MotionPlannerCfg.create(
            robot=robot_cfg,
            scene_model=scene_model,
            num_trajopt_seeds=num_trajopt_seeds,
            num_ik_seeds=num_ik_seeds,
            trajopt_optimizer_configs=trajopt_optimizer_configs,
            use_cuda_graph=use_cuda_graph,
            **_IK_OPTIONS,
        )
        config.trajopt_solver_config.interpolation_dt = 1 / 250
        self.motion_gen = MotionPlanner(config)
        self.motion_gen.warmup(enable_graph=True, num_warmup_iterations=3)

        batch_config = MotionPlannerCfg.create(
            robot=robot_cfg,
            scene_model=scene_model,
            num_trajopt_seeds=num_trajopt_seeds,
            num_ik_seeds=num_ik_seeds,
            trajopt_optimizer_configs=trajopt_optimizer_configs,
            use_cuda_graph=use_cuda_graph,
            max_batch_size=CONFIGS.ROTATE_NUM,
            **_IK_OPTIONS,
        )
        batch_config.trajopt_solver_config.interpolation_dt = 1 / 250
        self.motion_gen_batch = BatchMotionPlanner(batch_config)
        self.motion_gen_batch.warmup(enable_graph=True, num_warmup_iterations=3)

        self.tool_frame = self.motion_gen.tool_frames[0]
        self._device = self.motion_gen.device_cfg.device

    @_keeps_global_rng
    def reset(self):
        self.motion_gen.reset_seed()
        self.motion_gen_batch.reset_seed()

    def _plan_is_valid(self, position, velocity):
        axes = tuple(range(1, position.ndim))
        return (np.isfinite(position).all(axis=axes) & np.isfinite(velocity).all(axis=axes)
                & (np.abs(np.nan_to_num(position, nan=1e9)).max(axis=axes) < 4 * np.pi))

    def _base_frame_target(self, target_gripper_pose, arms_tag):
        world_base_pose = np.concatenate([
            np.array(self.robot_origion_pose.p),
            np.array(self.robot_origion_pose.q),
        ])
        world_target_pose = np.concatenate([np.array(target_gripper_pose.p), np.array(target_gripper_pose.q)])
        target_pose_p, target_pose_q = _trans_from_world_to_base(world_base_pose, world_target_pose)
        if not ("aloha-agilex" in self.yml_path):
            target_pose_p = target_pose_p + np.array(self.frame_bias)
            return target_pose_p, target_pose_q
        from envs.robot.planner import _aloha_yaw

        T_target = t3d.affines.compose(target_pose_p, t3d.quaternions.quat2mat(target_pose_q), [1, 1, 1])
        T_bias = t3d.affines.compose(self.frame_bias, np.eye(3), [1, 1, 1])
        rot = t3d.axangles.axangle2mat([0, 0, 1], _aloha_yaw(arms_tag))
        T_rot = t3d.affines.compose([0, 0, 0], rot, [1, 1, 1])
        T_new = T_rot @ T_bias @ T_target
        return T_new[:3, 3], t3d.quaternions.mat2quat(T_new[:3, :3])

    def _start_state(self, curr_joint_pos, batch):
        joint_indices = [self.all_joints.index(name) for name in self.active_joints_name if name in self.all_joints]
        joint_angles = [round(curr_joint_pos[index], 5) for index in joint_indices]  # avoid the precision problem
        position = torch.tensor(joint_angles, dtype=torch.float32, device=self._device).reshape(1, -1)
        start = JointState.from_position(position.repeat(batch, 1), joint_names=self.active_joints_name)
        return self.motion_gen.kinematics.get_active_js(start)

    def _goal_pose(self, poses):
        poses = torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self._device)
        return Pose(poses[:, :3], poses[:, 3:])

    def _hold_metric_is_valid(self, hold_vec_weight, start_state, goal_pose):
        # Same feasibility test cuRobo v0.7 applies before planning with hold_partial_pose.
        start_pose = self.motion_gen.compute_kinematics(start_state).tool_poses.get_link_pose(self.tool_frame)
        local = goal_pose.compute_local_pose(start_pose)
        if torch.count_nonzero(hold_vec_weight[:3] > 0.0) > 0:
            identity = Pose.from_list([0, 0, 0, 1, 0, 0, 0], device_cfg=self.motion_gen.device_cfg)
            if torch.max(local.angular_distance(identity)) > 0.05:
                return False
        return torch.count_nonzero(torch.abs(local.position[..., hold_vec_weight[3:] > 0.0]) > 0.005) == 0

    def _set_pose_metric(self, planner, metric):
        planner.ik_solver.update_pose_cost_metric({self.tool_frame: metric})
        planner.trajopt_solver.update_pose_cost_metric({self.tool_frame: metric})

    def _arm_trajectory(self, trajectory):
        trajectory = trajectory.reorder(self.active_joints_name)
        return trajectory.position.cpu().numpy(), trajectory.velocity.cpu().numpy()

    def _plan_attempts(self, planner, goal, start_state, max_attempts):
        # cuRobo v0.7's MotionGenPlanConfig defaults, which RoboTwin was tuned with.
        # cuRoboV2's own loop graph-seeds from the first or second attempt and has no
        # timeout, so unreachable targets take tens of seconds.
        start_time = time.time()
        best = None
        for attempt in range(max_attempts):
            graph_attempt = 0 if attempt >= _GRAPH_FROM_ATTEMPT else max_attempts
            # Each plan_pose call below is cuRoboV2's attempt 0.
            planner.config.distinct_trajopt_seed_attempt = 0 if attempt >= _DISTINCT_FROM_ATTEMPT else 1
            result = planner.plan_pose(goal, start_state, max_attempts=1, enable_graph_attempt=graph_attempt)
            if result is not None:
                if best is None:
                    best = result
                elif isinstance(planner, BatchMotionPlanner):
                    solved = best.success.reshape(result.success.shape[0], -1).any(dim=-1)
                    newly_solved = result.success.reshape(solved.shape[0], -1).any(dim=-1) & ~solved
                    if newly_solved.any():
                        best.copy_at_batch_indices(result, newly_solved)
                else:
                    best = result
                if bool(best.success.reshape(best.success.shape[0], -1).any(dim=-1).all()):
                    break
            if time.time() - start_time > _PLAN_TIMEOUT_S:
                break
        return best

    def _plan(self, planner, start_state, goal_pose, constraint_pose, max_attempts):
        goal = GoalToolPose.from_poses({self.tool_frame: goal_pose}, num_goalset=1)
        if constraint_pose is None:
            return self._plan_attempts(planner, goal, start_state, max_attempts)
        hold_vec_weight = torch.as_tensor(constraint_pose, dtype=torch.float32, device=self._device)
        if not self._hold_metric_is_valid(hold_vec_weight, start_state, goal_pose):
            return None
        self._set_pose_metric(planner, PoseCostMetric(hold_partial_pose=True, hold_vec_weight=hold_vec_weight))
        try:
            return self._plan_attempts(planner, goal, start_state, max_attempts)
        finally:
            self._set_pose_metric(planner, PoseCostMetric.reset_metric())

    @_keeps_global_rng
    def plan_path(
        self,
        curr_joint_pos,
        target_gripper_pose,
        constraint_pose=None,
        arms_tag=None,
    ):
        target_pose_p, target_pose_q = self._base_frame_target(target_gripper_pose, arms_tag)
        goal_pose = self._goal_pose([list(target_pose_p) + list(target_pose_q)])
        start_state = self._start_state(curr_joint_pos, 1)
        result = self._plan(self.motion_gen, start_state, goal_pose, constraint_pose, max_attempts=10)

        if result is None or not bool(result.success.any()):
            return {"status": "Fail"}
        position, velocity = self._arm_trajectory(result.get_interpolated_plan())
        position, velocity = position.reshape(-1, position.shape[-1]), velocity.reshape(-1, velocity.shape[-1])
        if not self._plan_is_valid(position[None], velocity[None])[0]:
            return {"status": "Fail"}
        return {"status": "Success", "position": position, "velocity": velocity}

    @_keeps_global_rng
    def plan_batch(
        self,
        curr_joint_pos,
        target_gripper_pose_list,
        constraint_pose=None,
        arms_tag=None,
    ):
        """
        Plan a batch of trajectories for multiple target poses.

        Output:
            - result['status']: numpy array of "Success"/"Failure" per pose
            - result['position']: joint positions, shape (n x m x l), padded to the longest plan
            - result['velocity']: joint velocities with the same shape as position
        """
        num_poses = len(target_gripper_pose_list)
        poses = []
        for target_gripper_pose in target_gripper_pose_list:
            p, q = self._base_frame_target(target_gripper_pose, arms_tag)
            poses.append(list(p) + list(q))
        goal_pose = self._goal_pose(poses)
        start_state = self._start_state(curr_joint_pos, num_poses)

        try:
            result = self._plan(self.motion_gen_batch, start_state, goal_pose, constraint_pose, max_attempts=10)
        except Exception:
            return {"status": ["Failure" for _ in range(num_poses)]}
        if result is None:
            return {"status": np.array(["Failure"] * num_poses, dtype=object)}

        success = result.success.reshape(num_poses, -1).any(dim=-1).cpu().numpy()
        status = np.array(["Success" if s else "Failure" for s in success], dtype=object)
        if np.all(status == "Failure"):
            return {"status": status}

        position, velocity = self._arm_trajectory(result.interpolated_trajectory)
        position = position.reshape(num_poses, -1, position.shape[-1])
        velocity = velocity.reshape(num_poses, -1, velocity.shape[-1])
        valid = self._plan_is_valid(position, velocity)
        return {
            "status": np.where(valid, status, "Failure").astype(object),
            "position": position,
            "velocity": velocity,
        }

    def plan_grippers(self, now_val, target_val):
        num_step = 200
        dis_val = target_val - now_val
        vals = np.linspace(now_val, target_val, num_step)
        return {"num_step": num_step, "per_step": dis_val / num_step, "result": vals}
