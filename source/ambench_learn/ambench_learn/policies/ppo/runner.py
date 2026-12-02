# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Aggregate task diagnostics for RSL-RL's native console and TensorBoard logger."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from rsl_rl.runners import OnPolicyRunner


def summarize_iteration_metrics(step_metrics: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average per-step rewards/states and sum terminal-event counts over the rollout.

    Reward metrics are already averaged over environments by the task. Failure
    reasons can overlap; only success, crash, and timeout form disjoint outcomes.
    Completed-episode fractions are omitted when the rollout has no completions.
    """
    summary = {}
    keys = dict.fromkeys(key for metrics in step_metrics for key in metrics)
    for key in keys:
        values = torch.stack([metrics[key] for metrics in step_metrics if key in metrics])
        summary[key] = values.sum() if key.startswith("Terminations/") else values.float().mean()
    if "Terminations/success" in summary:
        completed = sum(summary[f"Terminations/{name}"] for name in ("success", "crash", "timeout"))
        summary["Episodes/completed"] = completed
        if completed.item() > 0:
            for name in ("success", "crash", "timeout"):
                summary[f"Episodes/{name}_fraction"] = summary[f"Terminations/{name}"] / completed
    return summary


class LoggedOnPolicyRunner(OnPolicyRunner):
    """Keep standard RSL-RL output with correctly reduced per-iteration metrics."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        iteration = dict(locs)
        metrics = summarize_iteration_metrics(locs["ep_infos"])
        iteration["ep_infos"] = [metrics] if metrics else []
        super().log(iteration, width=width, pad=pad)
