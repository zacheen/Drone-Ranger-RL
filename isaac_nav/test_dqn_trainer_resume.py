"""Checks that a stage split at a boundary trains exactly as one run does. No Isaac Sim is needed, since a small
env with the wrapper's interface draws its rewards, ends and resets from the global generators.

    python isaac_nav/test_dqn_trainer_resume.py
"""
import os
import random
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dqn_2d_standalone_oscillation"))
sys.path.insert(0, HERE)

import isaac_config as ic  # noqa: E402
from dqn_2d_env import OUTCOMES  # noqa: E402
from dqn_config import DQNConfig  # noqa: E402
from dqn_trainer import train  # noqa: E402


class RandomEnv:
    """Episodes of up to max_steps with random states, rewards and terminations, auto-reset inside step()."""

    def __init__(self, device, num_envs=4, state_dim=6, max_steps=7):
        self.num_envs, self.state_dim, self.max_steps, self.device = num_envs, state_dim, max_steps, device
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self):
        self.step_count.zero_()
        return {"dqn_state": torch.randn(self.num_envs, self.state_dim, device=self.device)}, {}

    def step(self, actions):
        self.step_count += 1
        pre = torch.randn(self.num_envs, self.state_dim, device=self.device) + actions[:, :1]
        reward = torch.randn(self.num_envs, device=self.device)
        terminated = torch.rand(self.num_envs, device=self.device) < 0.1
        truncated = self.step_count >= self.max_steps
        done = terminated | truncated
        self.step_count[done] = 0
        reset_obs = torch.where(done[:, None], torch.randn(self.num_envs, self.state_dim, device=self.device), pre)
        return {"dqn_state": pre}, reward, terminated, truncated, {"reset_obs": {"dqn_state": reset_obs}}

    def last_outcomes(self):
        return [OUTCOMES[0]] * self.num_envs


def _cfg():
    return DQNConfig(**{**ic.ISAAC_DEFAULTS, "replay_buffer_size": 50, "batch_size": 8, "hidden_dim": 16,
                        "state_dim": 6, "replay_full_steps": 3})


def _run(out, deadline=None, resume_state=None, num_episodes=6, reset_every=2, device="cpu"):
    random.seed(0)
    torch.manual_seed(0)
    env = RandomEnv(device)
    state_path = os.path.join(out, "checkpoints", "s_state.pt")
    final = train(env, _cfg(), num_episodes, out, "s", max_steps_per_episode=5, save_every=0, log=lambda m: None,
                  reset_every=reset_every, state_path=state_path, resume_state=resume_state, deadline=deadline)
    return final, state_path


def _weights(path):
    return torch.load(path, map_location="cpu")


def test_split_run_matches_one_run():
    # Also on CUDA when there is a GPU, since generator states saved there must come back through the CPU.
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        _check_split(device)


def _check_split(device):
    with tempfile.TemporaryDirectory() as d:
        whole, _ = _run(os.path.join(d, "whole"), device=device)
        # deadline 0 stops at the first boundary, episode 2, and again at episode 4 on the second leg.
        part, state = _run(os.path.join(d, "split"), deadline=0, device=device)
        assert part is None and os.path.exists(state)
        part, _ = _run(os.path.join(d, "split"), deadline=0, resume_state=state, device=device)
        assert part is None
        part, _ = _run(os.path.join(d, "split"), resume_state=state, device=device)
        assert part is not None
        a, b = _weights(whole), _weights(part)
        assert all(torch.equal(a[k], b[k]) for k in a), "a split run ended with other weights than one run"


def test_resume_rejects_another_run_shape():
    with tempfile.TemporaryDirectory() as d:
        _, state = _run(os.path.join(d, "a"), deadline=0)
        try:
            _run(os.path.join(d, "a"), resume_state=state, num_episodes=8)
        except ValueError:
            return
        raise AssertionError("a state saved for 6 episodes resumed a run of 8")


def test_state_options_need_boundaries():
    with tempfile.TemporaryDirectory() as d:
        try:
            _run(d, deadline=0, reset_every=0)
        except ValueError:
            return
        raise AssertionError("a deadline was accepted with no boundary to stop at")


if __name__ == "__main__":
    for test in (test_split_run_matches_one_run, test_resume_rejects_another_run_shape,
                 test_state_options_need_boundaries):
        print(test.__name__)
        test()
    print("all tests passed")
