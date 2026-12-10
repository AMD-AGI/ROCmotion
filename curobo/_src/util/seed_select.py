# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Pick distinct, successful IK solutions to seed trajectory optimization."""

# Standard Library
from typing import Optional

# Third Party
import torch


def select_distinct_solutions(
    solution: torch.Tensor,
    success: torch.Tensor,
    num_select: int,
    min_distance: float,
    reference: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select up to ``num_select`` successful solutions that are pairwise apart.

    IK solutions are ranked by pose error, and many seeds converge to the same
    configuration, so the top ``num_select`` often repeat one solution and leave out
    other IK branches. Successful solutions are visited in rank order, or nearest to
    ``reference`` first when it is given, and one is kept when it is at least
    ``min_distance`` (joint-space L2) from every solution kept before it. Slots left
    empty are filled with the first kept solution. Problems with no successful
    solution keep their first ``num_select`` solutions unchanged.

    Args:
        solution: IK solutions ``[batch, num_solutions, dof]``, best first.
        success: Success mask ``[batch, num_solutions]``.
        num_select: Number of solutions to return per problem.
        min_distance: Minimum joint-space distance between kept solutions.
        reference: Optional joint positions ``[batch, dof]``, e.g. the current state.

    Returns:
        Selected solutions ``[batch, num_select, dof]``.
    """
    batch, num_solutions, dof = solution.shape
    if reference is not None:
        distance = torch.linalg.norm(solution - reference.view(batch, 1, dof), dim=-1)
        distance = torch.where(success, distance, torch.full_like(distance, float("inf")))
        order = torch.argsort(distance, dim=-1, stable=True)
        solution = torch.gather(solution, 1, order.unsqueeze(-1).expand(-1, -1, dof))
        success = torch.gather(success, 1, order)

    keep = torch.zeros_like(success)
    for i in range(num_solutions):
        candidate = success[:, i] & (keep.sum(dim=-1) < num_select)
        if i > 0:
            distance = torch.linalg.norm(solution[:, :i] - solution[:, i : i + 1], dim=-1)
            candidate = candidate & ~((distance < min_distance) & keep[:, :i]).any(dim=-1)
        keep[:, i] = candidate

    order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)[:, :num_select]
    selected = torch.gather(solution, 1, order.unsqueeze(-1).expand(-1, -1, dof))
    num_kept = keep.sum(dim=-1, keepdim=True)
    slot = torch.arange(num_select, device=solution.device).view(1, -1)
    fill = (slot >= num_kept) & (num_kept > 0)
    return torch.where(fill.unsqueeze(-1), selected[:, :1], selected)
