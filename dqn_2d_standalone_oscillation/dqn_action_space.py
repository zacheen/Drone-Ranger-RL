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


class QNetwork(nn.Module):
    def __init__(self, state_dim=None, action_dim=None, hidden_dim=None, memory=None):
        """memory, a MemoryLayout from the env's network_kwargs(), splits the state into
        its current part and memory tokens read by an AttentionMemory. None gives the plain network."""
        super().__init__()
        cfg = DQNConfig()
        state_dim = state_dim if state_dim is not None else cfg.state_dim
        action_dim = action_dim if action_dim is not None else cfg.num_actions
        hidden_dim = hidden_dim if hidden_dim is not None else cfg.hidden_dim
        if action_dim != NUM_SPEEDS * NUM_TURNS:
            raise ValueError(f"the two-head network outputs {NUM_SPEEDS * NUM_TURNS} actions, got action_dim={action_dim}")
        self.memory_layout = memory
        if memory is not None:
            current_dim, memory_steps, token_dim = MemoryLayout(*memory)
            if current_dim + memory_steps * token_dim != state_dim:
                raise ValueError(f"memory layout {memory} does not add up to state_dim {state_dim}")
            self.attention = AttentionMemory(current_dim, memory_steps, token_dim)
            state_dim = current_dim + MEMORY_EMBED
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # LayerNorm before each ReLU, as in Gallici et al., Simplifying Deep Temporal Difference Learning (ICLR 2025).
        # Its parameters are new state_dict keys, so checkpoints trained without it do not load into this network.
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.speed_head = nn.Linear(hidden_dim, NUM_SPEEDS)
        self.turn_head = nn.Linear(hidden_dim, NUM_TURNS)

    def forward(self, x):
        if self.memory_layout is not None:
            current_dim, memory_steps, token_dim = self.memory_layout
            lead = x.shape[:-1]
            x = x.reshape(-1, x.shape[-1])
            current = x[:, :current_dim]
            tokens = x[:, current_dim:].reshape(-1, memory_steps, token_dim)
            x = torch.cat([current, self.attention(current, tokens)], dim=-1).reshape(*lead, -1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        # Q(s, speed, turn) = Q_speed + Q_turn, flattened to the action index order above.
        q = self.speed_head(x).unsqueeze(-1) + self.turn_head(x).unsqueeze(-2)
        return q.flatten(start_dim=-2)
