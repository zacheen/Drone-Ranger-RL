"""Tests for the GRU memory beside the attention window. Run directly, no pytest."""
import torch

import dqn_2d_env as E
from dqn_action_space import PlainActor, QNetwork, RecurrentActor, RecurrentInput, discrete_action_to_continuous
from dqn_config import DQNConfig
from nstep import NStepAccumulator
from replay_buffer import RecurrentReplayBuffer, TokenHistory, make_replay_buffer

WINDOW, HIDDEN, BURN_IN, GRAD_STEPS = 4, 6, 6, 3


def _cfg(**extra):
    return DQNConfig(attention_memory=WINDOW, gru_hidden=HIDDEN, gru_burn_in=BURN_IN, gru_grad_steps=GRAD_STEPS,
                     obstacle_speed_max=1.0, **extra)


def _env_and_net(n, cfg=None):
    env = E.InertialDroneNav2DEnv(n, cfg or _cfg(), "cpu", num_obstacles=8)
    net = QNetwork(env.state_dim, env.cfg.num_actions, env.cfg.hidden_dim, **env.network_kwargs())
    return env, net


def test_actor_state_is_the_gru_over_the_episode():
    """While acting, each env's GRU state is the GRU run from zeros over every token of its episode so far, and
    its position is the env's step count, across episode ends."""
    torch.manual_seed(3)
    n = 4
    env, net = _env_and_net(n)
    actor = net.actor()
    assert isinstance(actor, RecurrentActor)
    state = env.reset()[0]["dqn_state"]
    episode_tokens = [[] for _ in range(n)]
    checked = restarts = 0
    for _ in range(400):
        actor(state)
        assert torch.equal(actor.position, env.step_count)
        for i in range(n):
            if not episode_tokens[i]:
                assert (actor.hidden[i] == 0).all()
                continue
            tokens = torch.stack(episode_tokens[i]).unsqueeze(0)
            want = net.absorb(torch.zeros(1, HIDDEN), tokens, 0)[0]
            assert torch.allclose(actor.hidden[i], want, atol=1e-5), (i, len(episode_tokens[i]))
            checked += 1
        a = torch.randint(0, env.cfg.num_actions, (n,))
        _, _, terminated, truncated, info = env.step(discrete_action_to_continuous(a, "cpu", env.cfg))
        for i in range(n):
            episode_tokens[i].append(env.last_token[i].clone())
            if terminated[i] or truncated[i]:
                episode_tokens[i] = []
                restarts += 1
        state = info["reset_obs"]["dqn_state"]
    assert restarts > 0, "random flights should end some episodes"
    print(f"  acting: {checked} GRU states match the GRU over the episode's tokens, across {restarts} episode ends")


def test_replay_rebuilds_the_acting_state():
    """With the weights unchanged since acting, every sampled s rebuilds the GRU state and the Q values the env
    acted with, both when the burn-in reaches the episode start and when it starts from a stored state, and every
    s_next whose episode went on rebuilds the state acted with span steps later. 3-step rows are pushed as
    train_dqn.py pushes them, into a ring that has to grow."""
    torch.manual_seed(4)
    n, gamma = 4, 0.99
    env, net = _env_and_net(n)
    actor = net.actor()
    history = TokenHistory(8, n, env.token_dim, HIDDEN)
    buf = RecurrentReplayBuffer(300, env.state_dim, history, env.network_kwargs()["memory"], BURN_IN, GRAD_STEPS,
                                max_span=3)
    acc = NStepAccumulator(3, gamma, n, env.state_dim, "cpu")
    acted_q = {}
    state = env.reset()[0]["dqn_state"]
    for t in range(3000):
        q = actor(state)
        a = torch.randint(0, env.cfg.num_actions, (n,))
        step_in_episode = env.step_count + 1
        obs, reward, terminated, truncated, info = env.step(discrete_action_to_continuous(a, "cpu", env.cfg))
        token_step = actor.record(buf, env.last_token)
        for i in range(n):
            acted_q[(token_step, i)] = q[i].clone()
        env_i, s_n, a_n, r_n, s_next_n, term_n, disc_n, start_n = acc.add(
            state, a, reward, obs["dqn_state"], terminated, terminated | truncated, step_in_episode)
        keep = ((torch.rand(len(env_i)) < 0.6) & (t % 200 < 50)) | term_n
        span = step_in_episode[env_i] - start_n + 1
        buf.push(s_n[keep], a_n[keep], r_n[keep], s_next_n[keep], term_n[keep], disc_n[keep],
                 env_ids=env_i[keep], step=token_step, span=span[keep])
        state = info["reset_obs"]["dqn_state"]
        if t >= 800 and len(buf) == buf.capacity and set(buf.span.tolist()) == {1, 2, 3}:
            break
    assert len(buf) == buf.capacity and history.capacity_steps > 8
    slots = torch.arange(buf.capacity)
    s, s_next = buf._read_states(slots)
    assert isinstance(s, RecurrentInput) and s.grad_steps == GRAD_STEPS and s_next.grad_steps == 0
    step, span, env_ids = buf.step[slots], buf.span[slots], buf.env[slots]
    hidden, position = history.acted(step, env_ids)
    with torch.no_grad():
        assert torch.allclose(net.absorb(s.h0, s.tokens, 0), hidden, atol=1e-5)
        q = net(s)
        h_next = net.absorb(s_next.h0, s_next.tokens, 0)
    for k in slots.tolist():
        assert torch.allclose(q[k], acted_q[(int(step[k]), int(env_ids[k]))], atol=1e-5), k
    # s_next's acted state exists only when that step was taken in the same episode.
    later = step + span
    taken = later < history.next_step
    same = torch.zeros_like(taken)
    same[taken] = history.acted(later[taken], env_ids[taken])[1] == position[taken] + span[taken]
    assert torch.allclose(h_next[same], history.acted(later[same], env_ids[same])[0], atol=1e-5)
    from_start = int((position < BURN_IN).sum())
    assert 0 < from_start < buf.capacity, from_start
    print(f"  replay: all {buf.capacity} s rebuild their acted GRU state and Q values ({from_start} burn in from the "
          f"episode start), {int(same.sum())} s_next match the state acted with span steps later")


def test_gradient_reaches_only_the_last_grad_steps():
    torch.manual_seed(5)
    env, net = _env_and_net(1)
    tokens = torch.rand(2, 5, env.token_dim)
    tokens[..., -1] = 1.0
    tokens.requires_grad_(True)
    net.absorb(torch.zeros(2, HIDDEN), tokens, 2).sum().backward()
    assert (tokens.grad[:, :3] == 0).all() and (tokens.grad[:, 3:, :-1] != 0).any()
    print("  burn-in: gradient flows through the last gru_grad_steps tokens only")


def test_guards():
    env, net = _env_and_net(2)
    try:
        net(env.reset()[0]["dqn_state"])
    except TypeError:
        pass
    else:
        raise AssertionError("a QNetwork with a GRU must refuse a bare state tensor")
    actor = net.actor()
    state = env.reset()[0]["dqn_state"]
    actor(state)
    env.step(discrete_action_to_continuous(torch.zeros(2, dtype=torch.long), "cpu", env.cfg))
    try:
        net.actor()(env._get_obs()[0]["dqn_state"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("an actor must refuse to start in the middle of an episode")
    plain_env, plain = _env_and_net(2, DQNConfig(attention_memory=WINDOW))
    assert isinstance(plain.actor(), PlainActor) and plain.gru is None
    assert not isinstance(make_replay_buffer(plain_env.cfg, plain_env.state_dim, plain_env.network_kwargs()["memory"],
                                             2, "cpu"), RecurrentReplayBuffer)
    assert isinstance(make_replay_buffer(env.cfg, env.state_dim, env.network_kwargs()["memory"], 2, "cpu"),
                      RecurrentReplayBuffer)
    try:
        E.InertialDroneNav2DEnv(2, DQNConfig(attention_memory=0, gru_hidden=HIDDEN), "cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("a GRU without a memory window must be refused")
    print("  guards: a bare state, a start mid-episode and a GRU with no window are refused, the plain path is kept")


if __name__ == "__main__":
    for test in (test_actor_state_is_the_gru_over_the_episode, test_replay_rebuilds_the_acting_state,
                 test_gradient_reaches_only_the_last_grad_steps, test_guards):
        print(test.__name__)
        test()
    print("all tests passed")
