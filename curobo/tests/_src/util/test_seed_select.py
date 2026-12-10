# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for selecting distinct IK solutions as trajectory optimization seeds."""

# Third Party
import torch

# CuRobo
from curobo._src.util.seed_select import select_distinct_solutions

A = [0.0, 0.0]
B = [3.0, 0.0]
C = [0.0, 3.0]


def _select(solutions, success, num_select=4, min_distance=0.3):
    return select_distinct_solutions(
        torch.tensor([solutions]), torch.tensor([success]), num_select, min_distance
    )[0].tolist()


def test_duplicates_are_skipped_in_rank_order():
    selected = _select([A, A, B, A, C, A], [True] * 6)
    assert selected == [A, B, C, A]


def test_near_duplicates_within_distance_are_skipped():
    near_a = [0.1, 0.1]
    selected = _select([A, near_a, B], [True] * 3, num_select=2)
    assert selected == [A, B]


def test_failed_solutions_are_replaced_by_best_kept():
    selected = _select([B, A, C, A], [False, True, False, True])
    assert selected == [A, A, A, A]


def test_no_success_keeps_ranking():
    selected = _select([B, A, C, A], [False] * 4, num_select=3)
    assert selected == [B, A, C]


def test_nearest_to_reference_first():
    solutions = torch.tensor([[B, A, C, A]])
    success = torch.tensor([[True, True, True, False]])
    reference = torch.tensor([[0.0, 2.5]])
    selected = select_distinct_solutions(solutions, success, 3, 0.3, reference)
    assert selected[0].tolist() == [C, A, B]


def test_reference_ignores_failed_solutions():
    solutions = torch.tensor([[B, A, C]])
    success = torch.tensor([[True, False, True]])
    reference = torch.tensor([[0.0, 1.0]])
    selected = select_distinct_solutions(solutions, success, 2, 0.3, reference)
    assert selected[0].tolist() == [C, B]


def test_batched_problems_are_independent():
    solutions = torch.tensor([[A, A, B], [C, B, B]])
    success = torch.tensor([[True, True, True], [True, True, True]])
    selected = select_distinct_solutions(solutions, success, 2, 0.3)
    assert selected.tolist() == [[A, B], [C, B]]
