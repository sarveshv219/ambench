# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""External wrench commands must be flushed once on CPU and GPU physics."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires Isaac Sim")
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_single_wrench_flush_and_vertical_response(tmp_path, device):
    result = tmp_path / "passed"
    subprocess.run([sys.executable, __file__, str(result), device], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path, device: str) -> None:
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=device)
    env = None
    try:
        from ambench_learn.policies.ppo.runtime import PPOVecEnv, make_env

        env = PPOVecEnv(
            make_env(
                num_envs=2,
                device=device,
                seed=42,
                episode_length_s=20,
                embodiment="ua_quad",
                scenario="wipe_window_tracking",
                requested_history=True,
            )
        )
        task = env.unwrapped
        mass = task.robot.data.default_mass.to(env.device)
        writes = []
        original_write = task.robot.write_data_to_sim

        def counted_write():
            writes.append(True)
            original_write()

        task.robot.write_data_to_sim = counted_write
        with torch.inference_mode():
            for accelerate in (False, True):
                env.reset()
                writes.clear()
                initial = (task.robot.data.body_com_pos_w * mass.unsqueeze(-1)).sum(1) / mass.sum(1, keepdim=True)
                actions = torch.zeros((2, 11), device=env.device)
                if accelerate:
                    actions[:, 2] = actions.new_tensor((0.2, -0.2))
                for _ in range(150):
                    _, _, done, _ = env.step(actions)
                    assert not done.any()
                final = (task.robot.data.body_com_pos_w * mass.unsqueeze(-1)).sum(1) / mass.sum(1, keepdim=True)
                assert len(writes) == 150 * task.cfg.decimation
                expected = initial.new_tensor((0.3, -0.3)) if accelerate else initial.new_zeros(2)
                torch.testing.assert_close(final[:, 2] - initial[:, 2], expected, atol=0.005, rtol=0)
                print("WRENCH_FLUSH_RESPONSE", device, accelerate, (final - initial).tolist(), flush=True)
        result.write_text("passed\n")
    except BaseException:
        traceback.print_exc()
        launcher.app.app.post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    run_sim_check(Path(sys.argv[1]), sys.argv[2])
