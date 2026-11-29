"""Tests for the replay that rebuilds attention memory tokens. Run directly, no pytest."""
import torch

import dqn_2d_env as E
from dqn_action_space import discrete_action_to_continuous
from dqn_config import DQNConfig
from nstep import NStepAccumulator
from replay_buffer import HistoryReplayBuffer, TokenHistory

MEMORY = 120


SPEEDS = (0.0, 1.0)  # 1 m/s as the attention line is judged


def _env(n, num_obstacles, speed):
    env = E.InertialDroneNav2DEnv(n, DQNConfig(attention_memory=MEMORY, obstacle_speed_max=speed), "cpu",
                                  num_obstacles=num_obstacles)
    assert env.cfg.obs_velocity, "the tokens should carry the velocity input, as v8.1 trains with it"
    return env


def test_replay_rebuilds_the_states():
    """Every stored state rebuilds to the state the env produced, across resets, thinning, stretches in which no
    transition is pushed, and a ring that wraps. The short ring has to grow to keep the tokens still read."""
    for speed in SPEEDS:
        for ring in (2000, 8):
            history = _replay_round_trip(ring, speed)
            assert (history.capacity_steps > ring) == (ring == 8), (ring, history.capacity_steps)


def _replay_round_trip(ring, speed):
    torch.manual_seed(1)
    n = 4
    env = _env(n, num_obstacles=3, speed=speed)  # one obstacle would be obstacle 0, which never moves
    layout = env.network_kwargs()["memory"]
    history = TokenHistory(ring, n, env.token_dim)
    buf = HistoryReplayBuffer(300, env.state_dim, history, layout)
    ids = torch.arange(n)
    stored = {}
    state = env.reset()[0]["dqn_state"]
    for t in range(800):
        a = torch.randint(0, env.cfg.num_actions, (n,))
        obs, _, terminated, truncated, info = env.step(discrete_action_to_continuous(a, "cpu", env.cfg))
        token_step = buf.record_tokens(env.last_token)
        # Every 200 steps, 150 steps that push nothing, as stopped envs past replay_full_steps can.
        keep = (torch.rand(n) < 0.6) & (t % 200 < 50)
        slot0 = buf.pos
        buf.push(state[keep], a[keep], torch.zeros(n)[keep], obs["dqn_state"][keep], terminated[keep],
                 env_ids=ids[keep], step=token_step)
        for j, i in enumerate(keep.nonzero(as_tuple=True)[0].tolist()):
            stored[(slot0 + j) % buf.capacity] = (state[i].clone(), obs["dqn_state"][i].clone())
        state = info["reset_obs"]["dqn_state"]
    assert len(buf) == buf.capacity
    slots = torch.arange(buf.capacity)
    s, s_next = buf._read_states(slots)
    for k in slots.tolist():
        want_s, want_next = stored[k]
        assert torch.equal(s[k], want_s) and torch.equal(s_next[k], want_next), k
    print(f"  replay at up to {speed} m/s, ring of {ring} steps grown to {history.capacity_steps}: all {buf.capacity} "
          f"states rebuilt exactly")
    return history


def test_nstep_replay_rebuilds_the_states():
    """3-step rows pushed as train_dqn.py pushes them rebuild exactly the s and s_next the accumulator emitted, and
    keep their discount, across shortened windows at episode ends, thinning, stretches with no push and a ring that
    has to grow."""
    for speed in SPEEDS:
        _nstep_round_trip(speed)


def _nstep_round_trip(speed):
    torch.manual_seed(2)
    n, gamma = 4, 0.99
    env = _env(n, num_obstacles=8, speed=speed)  # random flights crash often, so windows end short
    history = TokenHistory(8, n, env.token_dim)
    buf = HistoryReplayBuffer(300, env.state_dim, history, env.network_kwargs()["memory"], max_span=3)
    acc = NStepAccumulator(3, gamma, n, env.state_dim, "cpu")
    stored = {}
    state = env.reset()[0]["dqn_state"]
    for t in range(5000):
        a = torch.randint(0, env.cfg.num_actions, (n,))
        step_in_episode = env.step_count + 1
        obs, reward, terminated, truncated, info = env.step(discrete_action_to_continuous(a, "cpu", env.cfg))
        token_step = buf.record_tokens(env.last_token)
        env_i, s_n, a_n, r_n, s_next_n, term_n, disc_n, start_n = acc.add(
            state, a, reward, obs["dqn_state"], terminated, terminated | truncated, step_in_episode)
        # Terminal rows are always kept, as in train_dqn.py, and they are where windows end short.
        keep = ((torch.rand(len(env_i)) < 0.6) & (t % 200 < 50)) | term_n
        span = step_in_episode[env_i] - start_n + 1
        assert torch.allclose(disc_n, gamma ** span.float())
        slot0 = buf.pos
        buf.push(s_n[keep], a_n[keep], r_n[keep], s_next_n[keep], term_n[keep], disc_n[keep],
                 env_ids=env_i[keep], step=token_step, span=span[keep])
        for j, k in enumerate(keep.nonzero(as_tuple=True)[0].tolist()):
            stored[(slot0 + j) % buf.capacity] = (s_n[k].clone(), s_next_n[k].clone(), float(disc_n[k]))
        state = info["reset_obs"]["dqn_state"]
        if t >= 800 and len(buf) == buf.capacity and set(buf.span.tolist()) == {1, 2, 3}:
            break
    assert len(buf) == buf.capacity and set(buf.span.tolist()) == {1, 2, 3}, set(buf.span.tolist())
    slots = torch.arange(buf.capacity)
    s, s_next = buf._read_states(slots)
    for k in slots.tolist():
        want_s, want_next, want_disc = stored[k]
        assert torch.equal(s[k], want_s) and torch.equal(s_next[k], want_next), k
        assert abs(float(buf.discount[k]) - want_disc) < 1e-6, k
    assert len(buf.sample(16)) == 6 and len(buf.sample_prioritized(16, 0.4)) == 8
    print(f"  3-step replay at up to {speed} m/s, ring grown to {history.capacity_steps}: all {buf.capacity} states "
          f"and discounts rebuilt")


def test_layout_must_match_the_state():
    env = _env(2, num_obstacles=3, speed=0.0)
    layout = env.network_kwargs()["memory"]
    try:
        HistoryReplayBuffer(10, env.state_dim + 1, TokenHistory(8, 2, env.token_dim), layout)
    except ValueError:
        pass
    else:
        raise AssertionError("a layout that does not split the state must be refused")
    print("  layout: refused when it does not split the state")


if __name__ == "__main__":
    for test in (test_replay_rebuilds_the_states, test_nstep_replay_rebuilds_the_states,
                 test_layout_must_match_the_state):
        print(test.__name__)
        test()
    print("all tests passed")
