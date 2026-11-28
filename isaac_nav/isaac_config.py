"""Isaac's own defaults for every DQNConfig field.

DQNConfig in dqn_config.py defines the fields and their meaning for both sides, but its defaults are the 2D
baseline and change whenever 2D promotes one. The Isaac entry points take their defaults from here instead, so
a 2D default reaches Isaac only when this file changes. The values started at the 2D defaults of the sync point
sep_dev (baseline v8, 826f7f2), and isaac_v8.1 took proximity_clearance and action_history from baseline v8.1.

Every field must be listed. A field added to or removed from DQNConfig makes the import fail, since a missing
one would silently take the 2D default.
"""
import argparse
from dataclasses import fields

from dqn_config import DQNConfig, config_from_args  # noqa: F401  config_from_args is re-exported unchanged

# What the policy sees and is rewarded for: network shape, actions, sensors, state and reward. A 2D result
# with a different value is adopted here only after an Isaac experiment.
TASK_DEFAULTS = {
    "state_dim": 5,
    "num_actions": 12,
    "hidden_dim": 128,
    "forward_speed": 1.5,
    "turn_rate": 0.8,
    "max_xy_vel": 2.5,
    "max_yaw_rate": 1.57,
    "progress_weight": 0.05,
    "progress_mode": "distance",
    "proximity_penalty": 0.03,
    "proximity_margin": 0.3,
    "proximity_shape": "inverse_square",
    "proximity_min_clearance": 0.03,
    # isaac_v8.0 used "sensor". Resuming an earlier run with --resume_state, or keeping its reward, needs it back.
    "proximity_clearance": "true",
    "proximity_travel_ref": 0.15,
    # Read only by the 2D InertialDroneNav2DEnv. Isaac's dynamics come from its own physics.
    "inertia_tau_min": 0.1,
    "inertia_tau_max": 0.3,
    "inertia_accel_min": 3.0,
    "inertia_accel_max": 6.0,
    "inertia_delay_min": 1,
    "inertia_delay_max": 4,
    "inertia_substeps": 5,
    "inertia_seed": 12345,
    "obs_velocity": 1,
    "camera_count": 1,
    "sensor_min_range": 0.4,
    # isaac_v8.0 used 0. A checkpoint trained with 0 loads only with --action_history 0.
    "action_history": 3,
}

# How the policy is trained. Isaac collects from parallel envs at its own rate, so these may be tuned apart
# from 2D.
TRAINING_DEFAULTS = {
    "replay_buffer_size": 500000,
    "batch_size": 128,
    "learning_rate": 0.001,
    "lr_final_fraction": 0.1,
    "lr_decay_start": 0.6667,
    "gamma": 0.99,
    "n_step": 3,
    "epsilon_start": 1.0,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.995,
    "target_update_every": 20,
    "target_tau": 0.0005,
    "resume_epsilon": 0.3,
    "explore_hold_mu": 2.0,
    "explore_max_hold": 100,
    "replay_full_steps": 200,
    "replay_late_fraction": 0.1,
    "replay_keep_stopped": 1,
    "per_alpha": 0.0,
    "per_beta_start": 0.4,
    "per_eps": 0.001,
    "weight_decay": 0.001,
}

ISAAC_DEFAULTS = {**TASK_DEFAULTS, **TRAINING_DEFAULTS}


def check_fields(defaults=None):
    """Raise unless every DQNConfig field is listed exactly once across TASK_DEFAULTS and TRAINING_DEFAULTS."""
    task, training = (TASK_DEFAULTS, TRAINING_DEFAULTS) if defaults is None else defaults
    names = {f.name for f in fields(DQNConfig)}
    both = task.keys() & training.keys()
    listed = task.keys() | training.keys()
    missing, unknown = sorted(names - listed), sorted(listed - names)
    if both or missing or unknown:
        raise RuntimeError(f"isaac_config.py is out of step with DQNConfig: in both groups {sorted(both)}, "
                           f"missing {missing}, no longer in DQNConfig {unknown}. Choose Isaac's value for each "
                           "new field, which keeps Isaac as it was unless an Isaac experiment says otherwise.")


check_fields()


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add one --<field> argument per DQNConfig field, defaulting to Isaac's value, for config_from_args."""
    for f in fields(DQNConfig):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=ISAAC_DEFAULTS[f.name])
