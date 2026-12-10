# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Pick the 2*pi-equivalent of revolute joint positions that is closest to a reference."""

# Standard Library
import math

# Third Party
import torch

TWO_PI = 2.0 * math.pi


def wrap_joint_positions_to_reference(
    position: torch.Tensor,
    reference: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """Shift joints by multiples of 2*pi to the equivalent position closest to ``reference``.

    Only joints whose limit range spans more than 2*pi have more than one equivalent
    position, e.g. continuous joints (parsed with [-2*pi, 2*pi] limits) or arms with
    +-2*pi revolute limits. Inverse kinematics on such joints can return a solution
    several turns away from the current state, which trajectory optimization then has
    to unwind. Joints are treated as revolute; prismatic joints never span 2*pi.

    Args:
        position: Joint positions ``[..., dof]``.
        reference: Reference joint positions broadcastable to ``position``.
        lower: Lower joint limits ``[dof]``.
        upper: Upper joint limits ``[dof]``.

    Returns:
        Joint positions with the same forward kinematics, each within its limits.
    """
    periodic = (upper - lower) > TWO_PI
    shifted = position + TWO_PI * torch.round((reference - position) / TWO_PI)
    shifted = torch.where(shifted > upper, shifted - TWO_PI, shifted)
    shifted = torch.where(shifted < lower, shifted + TWO_PI, shifted)
    within_limits = (shifted >= lower) & (shifted <= upper)
    return torch.where(periodic & within_limits, shifted, position)
