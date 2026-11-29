"""
Experience replay for train_dqn.py.

ReplayBuffer stores every state whole. HistoryReplayBuffer stores only the current part of each state
and rebuilds its memory tokens from a TokenHistory on sampling, because with attention_memory 120 a whole
state holds 1840 inputs and 500k transitions of s and s_next would need about 7.4 GB. RecurrentReplayBuffer
also keeps the GRU state each env acted with, from which training rebuilds a sampled state's GRU state.
"""
import random

import torch

from dqn_action_space import RecurrentInput


class ReplayBuffer:
    """FIFO ring of preallocated CPU tensors holding the latest `capacity` transitions.

    A deque of per-transition tuples cost about 1.2 KB per transition,
    about 600 MB for a full 500k buffer, against about 200 bytes here.
    """

    def __init__(self, capacity, state_dim, alpha=0.0, eps=1e-3, device="cpu"):
        self.capacity = capacity
        self.alpha = alpha
        self.eps = eps
        self.device = device
        self._alloc_states(state_dim)
        self.a = torch.zeros(capacity, dtype=torch.long)
        self.r = torch.zeros(capacity)
        self.done = torch.zeros(capacity)
        self.discount = torch.zeros(capacity)  # gamma ** m per row, stays 0 unless an n-step push wrote it, so the one-step target must not read it
        self.priority = torch.zeros(capacity)
        self.max_priority = 1.0  # given to new transitions, so each is drawn at least about as often as any other
        self.pos = 0  # next slot to write
        self.size = 0

    def _alloc_states(self, state_dim):
        self.s = torch.zeros(self.capacity, state_dim)
        self.s_next = torch.zeros(self.capacity, state_dim)

    def _write_states(self, slots, s, s_next, env_ids, step, span):
        self.s[slots] = s.cpu()
        self.s_next[slots] = s_next.cpu()

    def _read_states(self, slots):
        return self.s[slots], self.s_next[slots]

    def _oldest_slot(self):
        return (self.pos - self.size) % self.capacity

    def record_tokens(self, tokens):
        """A plain state holds no memory tokens, so nothing is kept and push() gets no step to read."""
        return None

    def push(self, s, a, r, s_next, done, discount=None, env_ids=None, step=None, span=None):
        """Rows written in order, as consecutive appends to a deque would be.
        env_ids (the env of each row), step (the step all rows end at) and span (the steps each n-step row covers,
        1 when omitted) are read only by HistoryReplayBuffer."""
        n = s.shape[0]
        # Only the last `capacity` rows survive, as in a deque. Writing all of a larger batch would give
        # index_put_ duplicate slots, whose result PyTorch leaves undefined.
        first = max(n - self.capacity, 0)
        slots = (self.pos + first + torch.arange(n - first)) % self.capacity

        def tail(x):
            return x[first:] if torch.is_tensor(x) and x.dim() else x

        self._write_states(slots, s[first:], s_next[first:], tail(env_ids), tail(step), tail(span))
        self.a[slots] = a[first:].cpu()
        self.r[slots] = r[first:].cpu()
        self.done[slots] = done[first:].cpu().float()
        if discount is not None:
            self.discount[slots] = discount[first:].cpu()
        self.priority[slots] = self.max_priority
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size):
        # random.sample picks positions from the length alone, so drawing from range(size) and counting
        # from the oldest slot selects the same transitions random.sample over a deque of them would.
        slots = (torch.tensor(random.sample(range(self.size), batch_size)) + self._oldest_slot()) % self.capacity
        s, s_next = self._read_states(slots)
        return (s, self.a[slots].to(self.device), self.r[slots].to(self.device),
                s_next, self.done[slots].to(self.device), self.discount[slots].to(self.device))

    def sample_prioritized(self, batch_size, beta):
        """Draw slots with probability proportional to priority, with replacement.

        Returns the batch, then the slots (for update_priorities) and importance-sampling weights whose largest over the buffer is 1."""
        # Slots fill from 0 and wrap only once full, so the first `size` slots are exactly the stored ones.
        stored = self.priority[:self.size].double()
        # float64 because a float32 running sum near 5e5 cannot resolve priorities near per_eps ** per_alpha.
        cum = torch.cumsum(stored, 0)
        draws = torch.rand(batch_size, dtype=torch.float64) * cum[-1]
        slots = torch.searchsorted(cum, draws, right=True).clamp_(max=self.size - 1)
        # Scaling by the batch's own largest weight would leave the sampling bias in place even at beta 1.
        weights = (self.priority[slots].double() / stored.min()) ** -beta
        weights = weights.float().to(self.device)
        s, s_next = self._read_states(slots)
        return (s, self.a[slots].to(self.device), self.r[slots].to(self.device),
                s_next, self.done[slots].to(self.device), self.discount[slots].to(self.device), slots, weights)

    def update_priorities(self, slots, td_error):
        # A slot drawn twice in one batch gets the same TD error both times, so duplicate writes agree.
        p = (td_error.abs().cpu() + self.eps) ** self.alpha
        self.priority[slots] = p
        self.max_priority = max(self.max_priority, p.max().item())

    def __len__(self):
        return self.size


class TokenHistory:
    """Ring of the memory token every env produced at each recent step.

    Every step is written, including the ones the replay thins out, because a stored transition's
    memory needs every earlier step of its episode. The ring doubles rather than overwrite a step the
    caller still needs, since steps that push nothing to the replay, such as envs stopped past
    replay_full_steps with replay_late_fraction 0, would otherwise wrap it over live transitions."""

    def __init__(self, capacity_steps, num_envs, token_dim, hidden_dim=0):
        """hidden_dim above 0 also keeps, for every step, the GRU state each env acted with and how many earlier
        steps its episode had."""
        self.capacity_steps = capacity_steps
        self.tokens = torch.zeros(capacity_steps, num_envs, token_dim)
        self.step_id = torch.full((capacity_steps,), -1, dtype=torch.long)  # which step each row holds
        self.hidden = torch.zeros(capacity_steps, num_envs, hidden_dim) if hidden_dim else None
        self.position = torch.zeros(capacity_steps, num_envs, dtype=torch.long) if hidden_dim else None
        self.next_step = 0

    def write(self, tokens, keep_from=0, hidden=None, position=None):
        """Store one step's (num_envs, token_dim) tokens, and with a GRU its (num_envs, hidden_dim) states and
        (num_envs,) positions, keeping every step from keep_from on, and return that step's index."""
        if (self.hidden is None) != (hidden is None) or (hidden is None) != (position is None):
            raise ValueError("a TokenHistory takes GRU states and positions exactly when it was built with hidden_dim")
        step = self.next_step
        # An empty row holds -1, which a negative keep_from early in training would otherwise count as needed.
        while self.step_id[step % self.capacity_steps] >= max(keep_from, 0):
            self._grow()
        row = step % self.capacity_steps
        self.tokens[row] = tokens.cpu()
        if hidden is not None:
            self.hidden[row] = hidden.cpu()
            self.position[row] = position.cpu()
        self.step_id[row] = step
        self.next_step += 1
        return step

    def _grow(self):
        held = self.step_id >= 0
        steps = self.step_id[held]
        self.capacity_steps *= 2
        rows = steps % self.capacity_steps
        for name in ("tokens", "hidden", "position"):
            old = getattr(self, name)
            if old is not None:
                new = old.new_zeros(self.capacity_steps, *old.shape[1:])
                new[rows] = old[held]
                setattr(self, name, new)
        self.step_id = torch.full((self.capacity_steps,), -1, dtype=torch.long)
        self.step_id[rows] = steps

    def _rows(self, steps, wanted):
        """Ring rows of steps, checking that every wanted one is still held."""
        rows = steps % self.capacity_steps
        # write() keeps every step a stored transition reads, so a missing one is a bug, not padding.
        if (wanted & (self.step_id[rows] != steps)).any():
            raise RuntimeError("a stored transition reads a step the token ring no longer holds")
        return rows

    def gather(self, last_step, env_ids, count, memory_steps):
        """(B, memory_steps, token_dim) tokens of steps last_step, last_step - 1, ... of each env, the first
        `count` of them real and the rest zeros."""
        lag = torch.arange(memory_steps)
        steps = last_step.unsqueeze(1) - lag
        wanted = (lag < count.unsqueeze(1)) & (steps >= 0)
        rows = self._rows(steps, wanted)
        return self.tokens[rows, env_ids.unsqueeze(1)] * wanted.unsqueeze(-1)

    def acted(self, step, env_ids):
        """(GRU state (B, hidden_dim), position (B,)) each env acted with at its step."""
        rows = self._rows(step, torch.ones_like(step, dtype=torch.bool))
        return self.hidden[rows, env_ids], self.position[rows, env_ids]


class HistoryReplayBuffer(ReplayBuffer):
    """ReplayBuffer whose transitions keep the current part of each state and point into a TokenHistory
    for the memory tokens. Each step's tokens go in through record_tokens(), whose returned step is passed
    to that step's push() together with env_ids, and for n-step rows with each row's span."""

    def __init__(self, capacity, state_dim, history, layout, alpha=0.0, eps=1e-3, device="cpu", max_span=1):
        """layout is the MemoryLayout the env's network_kwargs() gives for states of state_dim inputs."""
        if layout.current_dim + layout.memory_steps * layout.token_dim != state_dim:
            raise ValueError(f"{layout} does not split a state of {state_dim} inputs")
        self.history = history
        # Set before super().__init__, which calls _alloc_states.
        self.layout = layout
        self.current_dim, self.memory_steps, self.token_dim = layout
        self.max_span = max_span
        super().__init__(capacity, state_dim, alpha, eps, device)

    @property
    def lookback(self):
        """Steps before a transition's first action that sampling it reads."""
        return self.memory_steps

    def record_tokens(self, tokens, hidden=None, position=None):
        """Write one step's tokens, with a GRU also the states and positions the envs acted with at it, without
        dropping any step the stored transitions still read, and return the step."""
        # n-step rows are pushed when their window closes, so a row written after the oldest one can start up to
        # max_span - 1 steps before it.
        keep_from = (int(self.step[self._oldest_slot()]) - self.lookback - (self.max_span - 1)
                     if self.size else 0)
        return self.history.write(tokens, keep_from, hidden, position)

    def _alloc_states(self, state_dim):
        self.s_current = torch.zeros(self.capacity, self.current_dim)
        self.s_next_current = torch.zeros(self.capacity, self.current_dim)
        self.step = torch.zeros(self.capacity, dtype=torch.long)  # the TokenHistory step of the transition's first action
        self.span = torch.ones(self.capacity, dtype=torch.long)  # steps from that action to s_next
        self.env = torch.zeros(self.capacity, dtype=torch.long)
        self.past = torch.zeros(self.capacity, dtype=torch.long)  # real tokens in s, the episode's earlier steps

    def _write_states(self, slots, s, s_next, env_ids, step, span):
        if env_ids is None or step is None:
            raise ValueError("HistoryReplayBuffer.push needs env_ids and step to find each transition's tokens")
        span = torch.ones(len(slots), dtype=torch.long) if span is None else span.cpu()
        if len(span) and int(span.max()) > self.max_span:
            raise ValueError(f"a row spans {int(span.max())} steps, more than this buffer's max_span {self.max_span}")
        s = s.cpu()
        self.s_current[slots] = s[:, :self.current_dim]
        self.s_next_current[slots] = s_next[:, :self.current_dim].cpu()
        # step is the step being pushed, where every row's window ends, so a row starts span - 1 steps earlier.
        self.step[slots] = (step.cpu() if torch.is_tensor(step) else step) - span + 1
        self.span[slots] = span
        self.env[slots] = env_ids.cpu()
        self.past[slots] = self.layout.real_count(s[:, self.current_dim:].reshape(-1, self.memory_steps, self.token_dim))

    def _read_states(self, slots):
        step, span, env, past = self.step[slots], self.span[slots], self.env[slots], self.past[slots]
        # s saw the steps before its first action. s_next also saw the span steps from that action on.
        s_tokens = self.history.gather(step - 1, env, past, self.memory_steps)
        s_next_tokens = self.history.gather(step + span - 1, env, (past + span).clamp(max=self.memory_steps),
                                            self.memory_steps)
        return (torch.cat([self.s_current[slots], s_tokens.flatten(start_dim=1)], dim=1),
                torch.cat([self.s_next_current[slots], s_next_tokens.flatten(start_dim=1)], dim=1))


class RecurrentReplayBuffer(HistoryReplayBuffer):
    """HistoryReplayBuffer whose sampled s and s_next are RecurrentInputs for a QNetwork with a GRU.

    A transition whose first action is at position p of its episode starts the GRU from the state the env
    acted with burn_in steps earlier, or at the episode start when p < burn_in, where that state is zeros
    and so exact. The stored state came from older weights, which the burn-in steps refresh. Every step's
    states and positions go in through record_tokens()."""

    def __init__(self, capacity, state_dim, history, layout, burn_in, grad_steps, alpha=0.0, eps=1e-3, device="cpu",
                 max_span=1):
        if history.hidden is None:
            raise ValueError("a RecurrentReplayBuffer needs a TokenHistory built with hidden_dim")
        if burn_in < 0 or grad_steps < 0:
            raise ValueError(f"gru_burn_in and gru_grad_steps must be >= 0, got {burn_in} and {grad_steps}")
        self.burn_in, self.grad_steps = burn_in, grad_steps
        super().__init__(capacity, state_dim, history, layout, alpha, eps, device, max_span)

    @staticmethod
    def lookback_for(memory_steps, burn_in):
        """lookback of a buffer with this window and burn-in. Static so make_replay_buffer can size the TokenHistory
        before the buffer exists."""
        return max(memory_steps, burn_in)

    @property
    def lookback(self):
        return self.lookback_for(self.memory_steps, self.burn_in)

    def _read_states(self, slots):
        s, s_next = super()._read_states(slots)
        step, span, env = self.step[slots], self.span[slots], self.env[slots]
        position = self.history.acted(step, env)[1]
        burn = position.clamp(max=self.burn_in)
        h0 = self.history.acted(step - burn, env)[0]
        # s absorbs the burn steps before its first action, s_next also the span steps from that action on.
        s_tokens = self.history.gather(step - 1, env, burn, self.burn_in).flip(1)
        s_next_tokens = self.history.gather(step + span - 1, env, burn + span, self.burn_in + self.max_span).flip(1)
        # s_next only feeds the no-grad target, so none of its tokens carry gradient.
        return RecurrentInput(s, h0, s_tokens, self.grad_steps), RecurrentInput(s_next, h0, s_next_tokens, 0)


def make_replay_buffer(cfg, state_dim, memory, num_envs, device):
    """memory is the env's MemoryLayout, or None for a plain state."""
    if memory is None:
        return ReplayBuffer(cfg.replay_buffer_size, state_dim, cfg.per_alpha, cfg.per_eps, device)
    lookback = (RecurrentReplayBuffer.lookback_for(memory.memory_steps, cfg.gru_burn_in) if cfg.gru_hidden
                else memory.memory_steps)
    # Enough while every env pushes every step. Thinning past replay_full_steps makes the buffer span more steps,
    # and the ring then grows instead of dropping tokens a stored transition reads.
    history = TokenHistory(cfg.replay_buffer_size // num_envs + lookback, num_envs, memory.token_dim, cfg.gru_hidden)
    if cfg.gru_hidden:
        return RecurrentReplayBuffer(cfg.replay_buffer_size, state_dim, history, memory, cfg.gru_burn_in,
                                     cfg.gru_grad_steps, cfg.per_alpha, cfg.per_eps, device, max_span=cfg.n_step)
    return HistoryReplayBuffer(cfg.replay_buffer_size, state_dim, history, memory, cfg.per_alpha, cfg.per_eps, device,
                               max_span=cfg.n_step)
