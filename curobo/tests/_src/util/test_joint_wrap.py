# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

# Standard Library
import math

# Third Party
import torch

# CuRobo
from curobo._src.util.joint_wrap import wrap_joint_positions_to_reference

LOWER = torch.tensor([-10.0, -10.0, -1.0, 0.0])
UPPER = torch.tensor([10.0, 10.0, 1.0, 0.04])


def test_moves_to_closest_equivalent():
    position = torch.tensor([3.925, 8.645, 0.5, 0.02])
    reference = torch.tensor([-0.9, 2.15, 0.0, 0.0])
    wrapped = wrap_joint_positions_to_reference(position, reference, LOWER, UPPER)
    assert torch.allclose(wrapped, torch.tensor([3.925 - 2 * math.pi, 8.645 - 2 * math.pi, 0.5, 0.02]))


def test_keeps_joints_with_limits_narrower_than_two_pi():
    position = torch.tensor([0.0, 0.0, 0.9, 0.03])
    reference = torch.tensor([0.0, 0.0, -0.9, 0.0])
    wrapped = wrap_joint_positions_to_reference(position, reference, LOWER, UPPER)
    assert torch.equal(wrapped, position)


def test_stays_within_limits():
    position = torch.tensor([-9.0, 9.5, 0.0, 0.0])
    reference = torch.tensor([-13.0, 15.0, 0.0, 0.0])
    wrapped = wrap_joint_positions_to_reference(position, reference, LOWER, UPPER)
    assert torch.allclose(wrapped, position)
    assert bool(((wrapped >= LOWER) & (wrapped <= UPPER)).all())


def test_broadcasts_over_seeds():
    position = torch.tensor([[[6.5, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0]]])
    reference = torch.zeros(1, 1, 4)
    wrapped = wrap_joint_positions_to_reference(position, reference, LOWER, UPPER)
    assert torch.allclose(wrapped[0, :, 0], torch.tensor([6.5 - 2 * math.pi, 0.2]))
