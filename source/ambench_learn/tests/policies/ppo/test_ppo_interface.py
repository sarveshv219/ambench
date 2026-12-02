# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the policy/controller boundary without starting Isaac Sim."""

import argparse
import copy
import json

import pytest
import torch

from ambench_learn.policies.ppo.interface import (
    POLICY_INTERFACE,
    add_perturbation_args,
    load_run_config,
    perturbation_config,
    policy_interface,
    position_actions,
    termination_reason,
    whole_body_policy_actions,
)


def test_actions_are_bounded_and_do_not_mutate_policy_output():
    actions = torch.tensor([[10.0, -10.0, 0.0], [-10.0, 10.0, 10.0]])
    original = actions.clone()
    positions = torch.tensor([[2.399, -1.499, 0.31], [-0.249, 1.499, 1.799]])
    poses = position_actions(actions, positions)
    torch.testing.assert_close(actions, original)
    torch.testing.assert_close(poses[:, :3], torch.tensor([[2.4, -1.5, 0.31], [-0.25, 1.5, 1.8]]))
    torch.testing.assert_close(poses[:, 3:7], torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1))
    assert (poses[:, 7] == -1.0).all()


def test_zero_action_holds_measured_position_after_reset():
    positions = torch.tensor([[0.0, 0.0, 1.0], [0.2, -0.3, 1.1]])
    poses = position_actions(torch.zeros_like(positions), positions)
    torch.testing.assert_close(poses[:, :3], positions)


def test_rejects_incompatible_action_shape():
    with pytest.raises(ValueError, match="shape"):
        position_actions(torch.zeros(2, 8), torch.zeros(2, 3))


def test_checkpoint_contract_rejects_silent_action_scale_change(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    metadata = {"interface": copy.deepcopy(POLICY_INTERFACE)}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    metadata["interface"]["action_scale_m"] = 0.5
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_quad_checkpoint_keeps_its_embodiment_and_state_layout(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    interface = policy_interface("ua_quad")
    assert interface["observation_dim"] == 55
    assert interface["version"] == 5
    assert interface["action_dim"] == 11
    assert interface["policy_hz"] == 150
    assert interface["controller_hz"] == 300
    assert interface["task"] == "PressButton-Am-UAQuad-Abs-PID-Direct-v0"
    assert POLICY_INTERFACE["observation_dim"] == 21
    metadata = {"interface": interface}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    metadata["interface"]["embodiment"] = "ee"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_old_quad_pose_weights_cannot_be_loaded_as_whole_body_commands(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    old = policy_interface("ua_quad")
    old.update(version=3, observation_dim=42, action_representation="ee_position_delta_env_local")
    (tmp_path / "run.json").write_text(json.dumps({"interface": old}))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_unrestricted_yaw_quad_weights_cannot_be_loaded_with_command_limits(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    old = policy_interface("ua_quad")
    old.update(version=4, yaw_limit_rad=3.141592653589793)
    (tmp_path / "run.json").write_text(json.dumps({"interface": old}))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_whole_body_contract_cannot_silently_change_control_authority(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    altered = policy_interface("ua_quad")
    altered["acceleration_limits_m_s2"][0] = 40.0
    (tmp_path / "run.json").write_text(json.dumps({"interface": altered}))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)
    assert policy_interface("ua_quad")["acceleration_limits_m_s2"] == [4.0, 4.0, 3.0]


def test_perturbations_restore_training_settings_and_allow_zero_override():
    parser = argparse.ArgumentParser()
    add_perturbation_args(parser)
    saved = perturbation_config(parser.parse_args(["--wind-force-max", "0.5", "--push-velocity-max", "0.3"]))
    assert perturbation_config(parser.parse_args([]), saved) == saved
    actual = perturbation_config(parser.parse_args(["--wind-force-max", "0"]), saved)
    assert actual["wind_force_max"] == 0.0
    assert actual["push_velocity_max"] == 0.3
    assert saved["wind_force_max"] == 0.5


@pytest.mark.parametrize(
    "arguments",
    [
        ["--wind-force-max", "-1"],
        ["--wind-force-max", "nan"],
        ["--push-velocity-max", "inf"],
        ["--push-interval-s", "2", "1"],
        ["--wind-interval-s", "0", "1"],
    ],
)
def test_rejects_invalid_perturbation_parameters(arguments):
    parser = argparse.ArgumentParser()
    add_perturbation_args(parser)
    with pytest.raises(ValueError):
        perturbation_config(parser.parse_args(arguments))


def test_crash_reason_takes_priority_over_success_and_timeout():
    outcomes = {
        name: torch.tensor([False, False])
        for name in ("ground_contact", "wall_contact", "out_of_bounds", "excessive_tilt", "crash", "success", "timeout")
    }
    outcomes["wall_contact"][0] = True
    outcomes["crash"][0] = True
    outcomes["success"][0] = True
    outcomes["timeout"][:] = True
    assert termination_reason(outcomes, 0) == "wall_contact"
    assert termination_reason(outcomes, 1) == "timeout"


@pytest.mark.parametrize("embodiment,observations,actions", [("ua_quad", 54, 11), ("ee", 38, 3)])
def test_wipe_tracking_contract_distinguishes_free_space_from_benchmark_wiping(
    tmp_path, embodiment, observations, actions
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    interface = policy_interface(embodiment, "wipe_window_tracking")
    assert interface["observation_dim"] == observations
    assert interface["critic_observation_dim"] == observations + 9
    assert interface["critic_observations"][0] == "actor_observations"
    assert interface["action_dim"] == actions
    assert interface["scenario"] == "wipe_window_tracking"
    assert interface["task"] != interface["benchmark_task"]
    metadata = {"interface": interface}
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    assert interface["version"] == 7
    assert len(interface["observations"]) == 13
    assert "button" not in str(interface["observations"])
    assert interface["reward_action_units"] == "normalized_applied_commands_after_slew_limiting"
    legacy = {"interface": {**interface, "version": 5}}
    (tmp_path / "run.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)
    interface["reference"]["period_s"] = 0.1
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_unknown_scenario_is_rejected_and_press_button_contract_is_preserved():
    with pytest.raises(ValueError, match="scenario"):
        policy_interface("ua_quad", "wipe_window")
    assert policy_interface("ua_quad") == policy_interface("ua_quad", "press_button")
    assert policy_interface("ua_quad")["version"] == 5
    assert "scenario" not in policy_interface("ua_quad")
    assert policy_interface("ee")["version"] == 3


@pytest.mark.parametrize("smoothness_source", ["applied", "requested"])
def test_wipe_ab_contract_round_trip_and_history(tmp_path, smoothness_source):
    interface = policy_interface(
        "ua_quad", "wipe_window_tracking", requested_history=True, smoothness_source=smoothness_source
    )
    assert interface["version"] == 8
    assert interface["observation_dim"] == 65
    assert interface["critic_observation_dim"] == 74
    assert interface["smoothness_source"] == smoothness_source
    original = policy_interface("ua_quad", "wipe_window_tracking")
    assert interface["observations"][:-1] == original["observations"]
    assert interface["observations"][-1] == "previous_requested_command_clipped_before_slew_limiting"
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    metadata = {"interface": interface}
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    metadata["interface"]["observation_dim"] = 54
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


@pytest.mark.parametrize(
    "embodiment,scenario,history,source",
    [
        ("ua_quad", "wipe_window_tracking", False, "requested"),
        ("ua_quad", "wipe_window_tracking", True, "invalid"),
        ("ua_quad", "press_button", True, "applied"),
        ("ee", "wipe_window_tracking", True, "applied"),
    ],
)
def test_invalid_wipe_ab_options_are_rejected(embodiment, scenario, history, source):
    with pytest.raises(ValueError):
        policy_interface(embodiment, scenario, requested_history=history, smoothness_source=source)


@pytest.mark.parametrize("history,actor,critic", [(False, 51, 60), (True, 59, 68)])
def test_acceleration_only_contract_preserves_history_and_loads(tmp_path, history, actor, critic):
    interface = policy_interface(
        "ua_quad", "wipe_window_tracking", policy_body_rate_actions=False, requested_history=history
    )
    assert interface["version"] == 9
    assert interface["action_dim"] == 8
    assert interface["observation_dim"] == actor
    assert interface["critic_observation_dim"] == critic
    assert interface["fixed_body_rates_b_rad_s"] == [0.0, 0.0, 0.0]
    assert "body_rate_limit_rad_s" not in interface
    assert interface["action_channels"][3] == "yaw"
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    metadata = {"interface": interface}
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    metadata["interface"]["action_dim"] = 11
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_acceleration_only_mapping_inserts_zero_feedforward_and_keeps_yaw_arm_order():
    actions = torch.tensor([[2.0, -2.0, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]])
    native = whole_body_policy_actions(actions, policy_body_rate_actions=False)
    expected = torch.tensor([[1.0, -1.0, 0.3, 0.0, 0.0, 0.0, -0.4, 0.5, -0.6, 0.7, -0.8, -1.0]])
    torch.testing.assert_close(native, expected)
    full = torch.cat((actions[:, :3], torch.zeros_like(actions[:, :3]), actions[:, 3:]), dim=-1)
    torch.testing.assert_close(native, whole_body_policy_actions(full))
    with pytest.raises(ValueError, match="8"):
        whole_body_policy_actions(torch.zeros(1, 11), policy_body_rate_actions=False)


@pytest.mark.parametrize("embodiment,scenario", [("ee", "wipe_window_tracking"), ("ua_quad", "press_button")])
def test_acceleration_only_layout_rejects_other_profiles(embodiment, scenario):
    with pytest.raises(ValueError, match="body-rate"):
        policy_interface(embodiment, scenario, policy_body_rate_actions=False)


def test_indi_checkpoint_restores_controller_and_rejects_modified_filter(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    interface = policy_interface("ua_quad", "wipe_window_tracking", requested_history=True, attitude_controller="indi")
    assert interface["action_dim"] == 11
    assert interface["observation_dim"] == 65
    assert interface["attitude_controller"] == "indi"
    metadata = {"interface": interface}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    interface["indi_filter_cutoff_hz"] = 40.0
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_indi_rejects_unsupported_task_profile():
    with pytest.raises(ValueError, match="INDI requires"):
        policy_interface("ee", "wipe_window_tracking", attitude_controller="indi")


def test_trajectory_checkpoint_keeps_reference_mode_and_rejects_silent_reaching(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    stationary = policy_interface("ua_quad", "wipe_window_tracking", requested_history=True, attitude_controller="indi")
    moving = policy_interface(
        "ua_quad",
        "wipe_window_tracking",
        requested_history=True,
        attitude_controller="indi",
        reference_mode="trajectory",
    )
    assert stationary["reference"]["mode"] == "stationary_pose_sampled_on_wipe_path"
    assert moving["reference"]["mode"] == "continuous_figure_eight"
    assert moving["observation_dim"] == stationary["observation_dim"] == 65
    assert moving["action_dim"] == stationary["action_dim"] == 11
    metadata = {"interface": moving}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(metadata))
    assert load_run_config(checkpoint) == metadata
    moving["reference"]["mode"] = "stationary_pose_sampled_on_wipe_path"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="interface"):
        load_run_config(checkpoint)


def test_reference_mode_validation():
    with pytest.raises(ValueError, match="Trajectory references require"):
        policy_interface("ua_quad", "press_button", reference_mode="trajectory")
    with pytest.raises(ValueError, match="Unsupported reference"):
        policy_interface("ua_quad", "wipe_window_tracking", reference_mode="invalid")
