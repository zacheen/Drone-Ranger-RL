"""
Shared action-space definition and Q-network for the DQN experiments --
train_dqn.py / dqn_diagnose.py / watch_dqn.py / q_sweep.py all import
from here instead of each keeping their own copy.

Each action is one of the SPEED_FRACTIONS of forward_speed, the first of
them zero so the drone can stop or turn in place, combined with a turn, none, left at +turn_rate or right at
-turn_rate. The Q-network scores the speed and the turn with separate
heads and adds them.

Compared to the deprecated v1 (4-action) design: v1's "turn toward
target" action set its raw vx input to 0, intending vx=0 -- but because
vx passes through a ((tanh(x)+1)/2) squash (used to force vx
non-negative), an input of exactly 0 maps to the MIDPOINT of the output
range (1.25 m/s), not the minimum. This made that one action the only
one that both moved forward AND adapted its turn direction to the
target, causing the network's learned policy to depend almost entirely
on that single accidental "smart" action -- fragile, and prone to
collapsing under any training disturbance (e.g. resuming from a
checkpoint). v1's other 3 actions had fixed turn directions blind to
where the target actually was.

v2 fixes this by making vx an explicit, correctly-computed value for
every action (no more "leave it at the default and hope it's 0"), and
by making the turn a choice of its own instead of overloading a
forward-motion action with adaptive steering.
"""
import functools
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn_config import DQNConfig, SPEED_FRACTIONS

_cfg = DQNConfig()

NUM_ACTIONS = _cfg.num_actions
STATE_DIM = _cfg.state_dim
# Action index = speed * NUM_TURNS + turn.
NUM_SPEEDS, NUM_TURNS = len(SPEED_FRACTIONS), 3
ACTION_NAMES = [f"{s}{t}" for s in ("stop", "slow", "mid", "fast") for t in ("", "_left", "_right")]


def _arctanh(y):
    return 0.5 * math.log((1 + y) / (1 - y))


_VX_ZERO_RAW = -10.0


@functools.lru_cache(maxsize=None)
def _raw_commands(forward_speed, turn_rate, max_xy_vel, max_yaw_rate):
    """Raw vx for each speed and raw yaw rate for a turn. vx's squash formula is
    ((tanh(x)+1)/2)*max_xy_vel (forces non-negative, see _apply_action in the env),
    so vx=v needs x = arctanh(2*v/max_xy_vel - 1). vx=0 would need arctanh(-1), which is
    infinite, so the stop uses x = _VX_ZERO_RAW, whose squash rounds to exactly 0 in float32."""
    speeds = [f * forward_speed for f in SPEED_FRACTIONS]
    if not all(0 <= v < max_xy_vel for v in speeds):
        raise ValueError(f"forward speeds {speeds} must lie in [0, max_xy_vel {max_xy_vel})")
    if not 0 < turn_rate < max_yaw_rate:
        raise ValueError(f"turn_rate {turn_rate} must lie strictly between 0 and max_yaw_rate {max_yaw_rate}")
    vx_raw = [_VX_ZERO_RAW if v == 0 else _arctanh(2 * v / max_xy_vel - 1) for v in speeds]
    return vx_raw, _arctanh(turn_rate / max_yaw_rate)


def discrete_action_to_continuous(action_idx: torch.Tensor, device, cfg: DQNConfig = None) -> torch.Tensor:
    """action_idx: (N,) values 0 to NUM_ACTIONS-1. Returns (N,3) continuous action
    tensor, ready to pass to env.step(). No dy parameter needed --
    unlike v1, turn direction is a discrete choice the network makes
    (left vs right), not something computed dynamically from dy's sign.
    Pass the run's cfg, the one its env squashes with. Without it the defaults
    are used, which is right only for a run that kept them."""
    cfg = cfg if cfg is not None else _cfg
    vx_raw, yaw_turn_raw = _raw_commands(cfg.forward_speed, cfg.turn_rate, cfg.max_xy_vel, cfg.max_yaw_rate)
    n = action_idx.shape[0]
    out = torch.zeros(n, 3, device=device)
    speed, turn = action_idx // NUM_TURNS, action_idx % NUM_TURNS
    out[:, 0] = torch.tensor(vx_raw, device=device)[speed]
    out[turn == 1, 2] = yaw_turn_raw
    out[turn == 2, 2] = -yaw_turn_raw
    return out


MEMORY_EMBED = 8
MEMORY_HEADS = 2


class MemoryLayout(NamedTuple):
    """How a state splits into its current part and the memory tokens that follow it."""
    current_dim: int
    memory_steps: int
    token_dim: int

    @staticmethod
    def real_count(tokens):
        """Real steps among (..., memory_steps, token_dim) tokens, read from the flag that ends each token."""
        return tokens[..., -1].sum(dim=-1).round().long()


def _lag_encoding(steps, dim):
    """Fixed sinusoidal encoding of how many steps back a token is."""
    lag = torch.arange(steps, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    enc = torch.zeros(steps, dim)
    enc[:, 0::2] = torch.sin(lag * freq)
    enc[:, 1::2] = torch.cos(lag * freq)
    return enc


class AttentionMemory(nn.Module):
    """One pre-norm attention block in which the current part of the state queries the episode's past
    tokens and returns a MEMORY_EMBED summary of them.

    A learned null token can always be attended to, so the first step of an episode, with no past tokens,
    is well defined."""

    def __init__(self, current_dim, memory_steps, token_dim):
        super().__init__()
        e = MEMORY_EMBED
        self.query_proj = nn.Linear(current_dim, e)
        self.token_proj = nn.Linear(token_dim - 1, e)  # the last input of a token is its real-step flag
        self.null_token = nn.Parameter(torch.zeros(1, 1, e))
        self.register_buffer("lag_encoding", _lag_encoding(memory_steps, e), persistent=False)
        self.attn_norm = nn.LayerNorm(e)
        self.attn = nn.MultiheadAttention(e, MEMORY_HEADS, batch_first=True)
        self.ffn_norm = nn.LayerNorm(e)
        self.ffn = nn.Sequential(nn.Linear(e, 4 * e), nn.ReLU(), nn.Linear(4 * e, e))

    def forward(self, current, tokens):
        """(B, current_dim) current parts and (B, memory_steps, token_dim) tokens to (B, MEMORY_EMBED)."""
        # Real tokens come first, so the slots past the longest past in the batch are all padding and skipped.
        longest = int(tokens[..., -1].sum(dim=1).max().round().item())
        tokens = tokens[:, :longest]
        query = self.query_proj(current).unsqueeze(1)
        keys = self.token_proj(tokens[..., :-1]) + self.lag_encoding[:longest]
        keys = torch.cat([self.null_token.expand(len(current), -1, -1), keys], dim=1)
        ignore = torch.cat([torch.zeros(len(current), 1, dtype=torch.bool, device=current.device),
                            tokens[..., -1] < 0.5], dim=1)
        kv = self.attn_norm(keys)
        summary = query + self.attn(self.attn_norm(query), kv, kv, key_padding_mask=ignore, need_weights=False)[0]
        summary = summary + self.ffn(self.ffn_norm(summary))
        return summary.squeeze(1)


class RecurrentInput(NamedTuple):
    """A sampled state for a QNetwork with a GRU. The GRU starts from h0, stored while acting, and absorbs the
    (B, L, token_dim) tokens oldest first. A row with fewer than L tokens has its padding first, flagged 0, so
    the last grad_steps columns are every row's newest tokens."""
    state: torch.Tensor
    h0: torch.Tensor
    tokens: torch.Tensor
    grad_steps: int

    def to(self, device):
        return RecurrentInput(self.state.to(device), self.h0.to(device), self.tokens.to(device), self.grad_steps)


class PlainActor:
    """Scores one decision of every env per call for a QNetwork without a GRU, which carries nothing between calls."""

    def __init__(self, net):
        self.net = net

    def __call__(self, state):
        return self.net(state)

    def record(self, buffer, tokens):
        """File one step's memory tokens in buffer and return the step its push() reads."""
        return buffer.record_tokens(tokens)


class RecurrentActor:
    """Scores one decision of every env per call for a QNetwork with a GRU, carrying each env's GRU state.

    A state's newest memory token is the step just taken, which advances the GRU state, and an empty memory
    marks an episode's first decision, which starts from zeros. So it must be called once per env step, with
    every env, from the first decision of every episode."""

    def __init__(self, net):
        self.net = net
        self.hidden = None  # (N, gru_hidden) GRU state each env's latest decision was scored with
        self.position = None  # (N,) earlier steps of that env's episode

    @torch.no_grad()
    def __call__(self, state):
        layout = self.net.memory_layout
        tokens = state[:, layout.current_dim:].reshape(len(state), layout.memory_steps, layout.token_dim)
        first = MemoryLayout.real_count(tokens) == 0
        if self.hidden is None:
            if not first.all():
                raise RuntimeError("a RecurrentActor must see every env from the first decision of its episode")
            self.hidden = state.new_zeros(len(state), self.net.gru.hidden_size)
            self.position = torch.zeros(len(state), dtype=torch.long, device=state.device)
        else:
            if len(state) != len(self.hidden):
                raise RuntimeError(f"a RecurrentActor built for {len(self.hidden)} envs got {len(state)}")
            advanced = self.net.gru(tokens[:, 0, :-1], self.hidden)
            self.hidden = torch.where(first.unsqueeze(1), torch.zeros_like(advanced), advanced)
            self.position = torch.where(first, torch.zeros_like(self.position), self.position + 1)
        return self.net.q_values(state, self.hidden)

    def record(self, buffer, tokens):
        """File one step's memory tokens in buffer with the GRU states and positions the envs acted with at it, and
        return the step its push() reads."""
        return buffer.record_tokens(tokens, self.hidden, self.position)


class QNetwork(nn.Module):
    def __init__(self, state_dim=None, action_dim=None, hidden_dim=None, memory=None, gru_hidden=0):
        """memory, a MemoryLayout from the env's network_kwargs(), splits the state into
        its current part and memory tokens read by an AttentionMemory. None gives the plain network.
        gru_hidden above 0 adds a GRU state over every memory token of the episode, see RecurrentActor."""
        super().__init__()
        cfg = DQNConfig()
        state_dim = state_dim if state_dim is not None else cfg.state_dim
        action_dim = action_dim if action_dim is not None else cfg.num_actions
        hidden_dim = hidden_dim if hidden_dim is not None else cfg.hidden_dim
        if action_dim != NUM_SPEEDS * NUM_TURNS:
            raise ValueError(f"the two-head network outputs {NUM_SPEEDS * NUM_TURNS} actions, got action_dim={action_dim}")
        self.memory_layout = memory
        self.gru = None
        if memory is not None:
            current_dim, memory_steps, token_dim = MemoryLayout(*memory)
            if current_dim + memory_steps * token_dim != state_dim:
                raise ValueError(f"memory layout {memory} does not add up to state_dim {state_dim}")
            self.attention = AttentionMemory(current_dim, memory_steps, token_dim)
            state_dim = current_dim + MEMORY_EMBED
            if gru_hidden:
                self.gru = nn.GRUCell(token_dim - 1, gru_hidden)  # the last input of a token is its real-step flag
                state_dim += gru_hidden
        elif gru_hidden:
            raise ValueError("the GRU reads the memory tokens, so gru_hidden needs a memory layout")
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # LayerNorm before each ReLU, as in Gallici et al., Simplifying Deep Temporal Difference Learning (ICLR 2025).
        # Its parameters are new state_dict keys, so checkpoints trained without it do not load into this network.
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.speed_head = nn.Linear(hidden_dim, NUM_SPEEDS)
        self.turn_head = nn.Linear(hidden_dim, NUM_TURNS)

    def forward(self, x):
        """Q values of a state tensor, or of a RecurrentInput for a network with a GRU."""
        if self.gru is None:
            return self.q_values(x)
        if not isinstance(x, RecurrentInput):
            raise TypeError("a QNetwork with a GRU scores a RecurrentInput, or acts one step at a time through actor()")
        return self.q_values(x.state, self.absorb(x.h0, x.tokens, x.grad_steps))

    def actor(self):
        """What scores one decision of every env per call and files each step in the replay."""
        return PlainActor(self) if self.gru is None else RecurrentActor(self)

    def absorb(self, h, tokens, grad_steps):
        """GRU state after absorbing (B, L, token_dim) tokens, oldest first, from h. A token flagged 0 leaves a
        row's state as it was. Gradient flows through the last grad_steps tokens only."""
        real = tokens[..., -1] > 0.5
        steps = tokens.shape[1]
        # Padding comes first in every row, so the leading columns no row has a token in are skipped.
        held = real.any(dim=0)
        first = int(held.float().argmax()) if held.any() else steps
        grad = torch.is_grad_enabled()
        for i in range(first, steps):
            with torch.set_grad_enabled(grad and i >= steps - grad_steps):
                h = torch.where(real[:, i:i + 1], self.gru(tokens[:, i, :-1], h), h)
        return h

    def q_values(self, x, h=None):
        """Q values of (..., state_dim) states, given their (..., gru_hidden) GRU states h when there is a GRU."""
        if self.memory_layout is not None:
            current_dim, memory_steps, token_dim = self.memory_layout
            lead = x.shape[:-1]
            x = x.reshape(-1, x.shape[-1])
            current = x[:, :current_dim]
            tokens = x[:, current_dim:].reshape(-1, memory_steps, token_dim)
            parts = [current, self.attention(current, tokens)]
            if self.gru is not None:
                if h is None:
                    raise ValueError("a QNetwork with a GRU needs the GRU state h of every state")
                parts.append(h.reshape(-1, h.shape[-1]))
            x = torch.cat(parts, dim=-1).reshape(*lead, -1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        # Q(s, speed, turn) = Q_speed + Q_turn, flattened to the action index order above.
        q = self.speed_head(x).unsqueeze(-1) + self.turn_head(x).unsqueeze(-2)
        return q.flatten(start_dim=-2)
