"""These tests need no Isaac Sim, so they run in the plain training env.

    python isaac_nav/test_isaac_config.py
"""
import argparse
import os
import sys
from dataclasses import fields

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dqn_2d_standalone_oscillation"))
sys.path.insert(0, HERE)

import isaac_config as ic  # noqa: E402
from dqn_config import DQNConfig  # noqa: E402


def _parse(argv):
    parser = argparse.ArgumentParser()
    ic.add_config_args(parser)
    return ic.config_from_args(parser.parse_args(argv))


def test_defaults_are_isaacs():
    cfg = _parse([])
    for name, value in ic.ISAAC_DEFAULTS.items():
        assert getattr(cfg, name) == value, (name, getattr(cfg, name), value)


def test_values_have_the_field_types():
    # argparse does not convert a non-string default, so a wrong type such as 0 for a float field would reach the config as an int.
    for f in fields(DQNConfig):
        assert type(ic.ISAAC_DEFAULTS[f.name]) is type(f.default), (f.name, ic.ISAAC_DEFAULTS[f.name], f.default)


def test_cli_overrides_a_default():
    cfg = _parse(["--learning_rate", "0.0005", "--proximity_clearance", "sensor", "--action_history", "0"])
    assert cfg.learning_rate == 0.0005 and cfg.proximity_clearance == "sensor" and cfg.action_history == 0
    assert cfg.weight_decay == ic.ISAAC_DEFAULTS["weight_decay"]


def test_check_fields_rejects_drift():
    task, training = dict(ic.TASK_DEFAULTS), dict(ic.TRAINING_DEFAULTS)
    ic.check_fields((task, training))
    cases = [
        ({k: v for k, v in task.items() if k != "camera_count"}, training),  # a field 2D added
        ({**task, "retired_field": 1}, training),  # a field 2D removed
        ({**task, "learning_rate": 0.001}, training),  # listed in both groups
    ]
    for case in cases:
        try:
            ic.check_fields(case)
        except RuntimeError:
            continue
        raise AssertionError("check_fields accepted a profile out of step with DQNConfig")


if __name__ == "__main__":
    for test in (test_defaults_are_isaacs, test_values_have_the_field_types, test_cli_overrides_a_default,
                 test_check_fields_rejects_drift):
        print(test.__name__)
        test()
    print("all tests passed")
