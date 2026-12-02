# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check metric reduction independently of simulator startup and episode length."""

import pytest
import torch

from ambench_learn.policies.ppo.runner import summarize_iteration_metrics


def test_metrics_exist_before_any_episode_finishes():
    metrics = [
        {
            "Reward/total": torch.tensor(reward),
            "Task/target_distance_m": torch.tensor(2.0),
            "Terminations/success": torch.tensor(0),
            "Terminations/crash": torch.tensor(0),
            "Terminations/timeout": torch.tensor(0),
        }
        for reward in (-0.1, -0.3)
    ]
    summary = summarize_iteration_metrics(metrics)
    assert summary["Reward/total"].item() == pytest.approx(-0.2)
    assert summary["Episodes/completed"].item() == 0
    assert "Episodes/success_fraction" not in summary


def test_terminal_counts_are_summed_and_episode_fractions_are_weighted():
    metrics = [
        {
            "Reward/total": torch.tensor(-0.1),
            "Terminations/success": torch.tensor(success),
            "Terminations/crash": torch.tensor(crash),
            "Terminations/timeout": torch.tensor(timeout),
            "Terminations/wall_contact": torch.tensor(crash),
            "Terminations/excessive_tilt": torch.tensor(crash),
        }
        for success, crash, timeout in ((1, 1, 0), (3, 0, 2))
    ]
    summary = summarize_iteration_metrics(metrics)
    assert summary["Terminations/success"].item() == 4
    assert summary["Terminations/crash"].item() == 1
    assert summary["Terminations/timeout"].item() == 2
    # Overlapping failure reasons must not double-count completed episodes.
    assert summary["Episodes/completed"].item() == 7
    assert summary["Episodes/success_fraction"].item() == pytest.approx(4 / 7)
    assert summary["Episodes/crash_fraction"].item() == pytest.approx(1 / 7)


def test_late_diagnostic_keys_are_not_dropped():
    summary = summarize_iteration_metrics([
        {"Reward/total": torch.tensor(-0.1)},
        {"Reward/total": torch.tensor(-0.3), "Task/extra": torch.tensor(0.5)},
    ])
    assert summary["Reward/total"].item() == pytest.approx(-0.2)
    assert summary["Task/extra"].item() == pytest.approx(0.5)
    assert summarize_iteration_metrics([]) == {}
