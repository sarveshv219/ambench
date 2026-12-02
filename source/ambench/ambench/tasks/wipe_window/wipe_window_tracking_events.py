# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Disturbance sampling for the non-contact wipe tracking learning stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch

if TYPE_CHECKING:
    from .wipe_window_tracking_env import WipeWindowTrackingRL


def sample_tracking_wind(env: WipeWindowTrackingRL, env_ids: torch.Tensor, max_force_n: float) -> None:
    """Sample a bounded force to hold until the next wind event."""
    env.wind_force_w[env_ids] = math_utils.sample_uniform(
        -max_force_n, max_force_n, (len(env_ids), 3), device=env.device
    )
