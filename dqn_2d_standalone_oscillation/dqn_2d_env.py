"""
Pure-2D, Isaac-Lab-free training environment -- isolates the DQN/reward/
network design from any Isaac Lab simulation detail (physics stepping,
attitude controller dynamics, camera rendering) to test whether the
oscillation/low-margin problem seen in q_sweep.py is caused by the DQN
side of things or by something in the Isaac Lab simulation layer.

Kinematics only: no thrust, no attitude, no gravity. Position and heading
are integrated directly from the same discrete action -> (vx, yaw_rate)
mapping used by the real environment. The control step is 0.1 s here, five
times Isaac Lab's 0.02 s (sim.dt=1/100 * decimation=2).

With distance_mode="ground_truth" (the default) two cameras turned half their
73 deg to either side cover 146 deg ahead with no gap, each split into
CAMERA_BINS equal bins:
    state = [fr_0..fr_4, fl_0..fl_4, dx, dy]
each an exact distance to the nearest obstacle surface in that bin
(obstacle_geometry.py), ordered from the right edge of the view to its left
edge, so a gap between two obstacles shows as a far bin between near ones.
Nothing more than 73 deg off the heading is seen. With distance_mode="camera"
the state keeps the real environment's layout, state = [d_front, d_left, d_right, dx, dy], with what
the Isaac env's three depth cameras would report (camera_emulation.py). With
num_obstacles=0 (Stage 0) both modes read 10.0 (max sensing range) in every
reading, what the real environment's cameras report when nothing is in view.

distance_mode="coords" is a diagnostic upper bound with no Isaac
counterpart. It replaces the three readings with k_nearest slots
(sx, sy, visible), the nearest surface point of each of the k_nearest
closest obstacles in the body frame, nearest first:
    state = [s1_x, s1_y, v1, ..., sK_x, sK_y, vK, dx, dy]
Its norm is the exact distance, with no sector and so no blind spot. An
obstacle beyond MAX_SENSE_RANGE or parked leaves its slot all zeros, so the
input size depends on k_nearest only and stays fixed across num_obstacles.

num_obstacles=1..8 (Stage 1) uses the layout of the collaborator's commit
1643e0e rather than the Isaac env's. The target is drawn as in Stage 0 and
redrawn until it lies MIN_START_TARGET_DIST from the start, then circles of
radius OBSTACLE_RADIUS are rejection-sampled in the same box, clear of the start
and the target, with obstacle 0 forced onto the start-target segment so it has
to be avoided. Touching an obstacle ends the episode as a crash. With
obstacle_speed_max > 0 every active obstacle from static_obstacles on moves at a
constant velocity drawn per episode (DQNConfig), and the state does not show
that velocity.

obstacle_layout="arena" flies inside a walled rectangle arena_width wide and
ARENA_LENGTH long, with ground_truth readings only. The four walls are boxes
that the readings see and that end the episode on contact like any obstacle. At reset
the start, the obstacles and the target lie in separate layers along its
length (the ARENA_* constants). A moving obstacle whose body has gone
completely behind a wall is replaced by a new moving one sliding in from
behind a wall, so the obstacles stay inside all episode. A wall is always
nearer than anything behind it along the same ray, so no reading ever shows an
obstacle appear or vanish.

Interface intentionally mirrors gymnasium's reset()/step() so train_dqn.py
needs minimal changes to switch environments.
"""
import math

import torch

from dqn_config import DQNConfig, SPEED_FRACTIONS
from camera_emulation import FAR_CLIP, TAN_HALF_FOV, camera_readings
from obstacle_geometry import _nearest_surface, obstacle_sector_distances, obstacle_surface_distance
from dqn_action_space import MemoryLayout

DT = 0.1  # seconds per control step, 10 Hz instead of Isaac Lab's 50 Hz
MAX_SENSE_RANGE = FAR_CLIP  # both distance modes cap at the cameras' far clip
# Three times the real env's 20 s episode_length_s. At 20 s about seven in eight evaluation timeouts
# reached the target when given 60 s.
EPISODE_LENGTH_S = 60.0
TARGET_POS_RANGE = 5.0   # start/target sampled uniformly in [-5, 5] on each axis
REACHED_THRESHOLD = 0.75
OUT_OF_BOUNDS_DIST = 40.0  # matches the real env's widened boundary

# Obstacle shape and crash rule of commit 1643e0e, circles and no boxes, with room for eight.
OBSTACLE_RADIUS = 0.5
CYLINDER_RADII = (OBSTACLE_RADIUS,) * 8
BOX_HALF_EXTENTS = ()
NUM_CYLINDERS = len(CYLINDER_RADII)
MAX_OBSTACLES = NUM_CYLINDERS + len(BOX_HALF_EXTENTS)
DRONE_RADIUS = 0.2  # a crash once the drone's center is this close to a surface
OBSTACLE_CLEARANCE = 0.5  # extra spawn gap around the start and the target
START_KEEPOUT = OBSTACLE_RADIUS + DRONE_RADIUS + OBSTACLE_CLEARANCE  # min center distance from the start
TARGET_KEEPOUT = OBSTACLE_RADIUS + REACHED_THRESHOLD + OBSTACLE_CLEARANCE  # min center distance from the target
PLACEMENT_ATTEMPTS = 30  # a slot still invalid after this many draws stays parked
# With obstacles, the target is redrawn until it lies this far from the start. Below about 2.77 m no
# spot on the middle half of the segment clears both keepouts, so obstacle 0 could not block the path.
MIN_START_TARGET_DIST = 3.0
OBSTACLE_LAYOUTS = ("box", "arena")
# The arena is centred on the origin with its length along y. From the bottom wall up it holds ARENA_BUFFER,
# the start's layer ARENA_SPAWN_DEPTH deep, ARENA_GAP, the obstacles' band ARENA_BAND_DEPTH deep, ARENA_GAP,
# the target's layer and ARENA_BUFFER. The layers apply at reset only.
ARENA_BUFFER = 1.0
ARENA_SPAWN_DEPTH = 1.0
ARENA_GAP = 2.0
ARENA_BAND_DEPTH = 4.0
ARENA_LENGTH = 2 * (ARENA_BUFFER + ARENA_SPAWN_DEPTH + ARENA_GAP) + ARENA_BAND_DEPTH
ARENA_START_Y = (-ARENA_LENGTH / 2 + ARENA_BUFFER, -ARENA_LENGTH / 2 + ARENA_BUFFER + ARENA_SPAWN_DEPTH)
ARENA_BAND_Y = (-ARENA_BAND_DEPTH / 2, ARENA_BAND_DEPTH / 2)
ARENA_TARGET_Y = (-ARENA_START_Y[1], -ARENA_START_Y[0])
ARENA_SIDE_MARGIN = 1.0  # the start and the target keep this far from the side walls
ARENA_WALL_THICKNESS = 0.2
# Equal to how far the band lies from the start's layer.
REPLACEMENT_DRONE_KEEPOUT = ARENA_GAP
SENSOR_HALF_FOV = math.atan(TAN_HALF_FOV)  # half of the cameras' 73 deg HFOV
CAMERA_BINS = 5
# Front-right then front-left, so the bins run right to left across both cameras. An offset of exactly
# SENSOR_HALF_FOV puts their shared edge on the heading.
CAMERA_OFFSETS = (-SENSOR_HALF_FOV, SENSOR_HALF_FOV)
CAMERA_NAMES = ("fr", "fl")
# ground_truth sectors as (offset, half width), CAMERA_BINS per camera from its right edge to its left edge.
# The bins of one camera tile exactly its 73 deg, so their minimum is that camera's single-sector reading.
GROUND_TRUTH_SECTORS = tuple(
    (cam + SENSOR_HALF_FOV * (2 * b + 1 - CAMERA_BINS) / CAMERA_BINS, SENSOR_HALF_FOV / CAMERA_BINS)
    for cam in CAMERA_OFFSETS for b in range(CAMERA_BINS))
# One camera on the heading (camera_count 1): CAMERA_BINS sectors tiling its 73 deg, right to left.
SINGLE_CAMERA_SECTORS = tuple(
    (SENSOR_HALF_FOV * (2 * b + 1 - CAMERA_BINS) / CAMERA_BINS, SENSOR_HALF_FOV / CAMERA_BINS)
    for b in range(CAMERA_BINS))
# Five cameras 72 deg apart (camera_count 5), the heading's first so its bins equal camera_count 1's, then left,
# right, rear left and rear right. Each 73 deg view overlaps its neighbours by 1 deg, so nothing within range goes
# unseen. A 2D diagnostic of what the narrow view costs, with no counterpart on the drone or in Isaac.
ALL_AROUND_OFFSETS = (0.0, 2 * math.pi / 5, -2 * math.pi / 5, 4 * math.pi / 5, -4 * math.pi / 5)
ALL_AROUND_SECTORS = tuple(
    (cam + SENSOR_HALF_FOV * (2 * b + 1 - CAMERA_BINS) / CAMERA_BINS, SENSOR_HALF_FOV / CAMERA_BINS)
    for cam in ALL_AROUND_OFFSETS for b in range(CAMERA_BINS))
SECTORS_BY_CAMERA_COUNT = {1: SINGLE_CAMERA_SECTORS, 2: GROUND_TRUTH_SECTORS, 5: ALL_AROUND_SECTORS}
DISTANCE_MODES = ("ground_truth", "camera", "coords")
DEFAULT_K_NEAREST = 3
PREV_ACTION_DIM = 3 + len(SPEED_FRACTIONS)
SIMILARITY_WINDOW = 20  # steps back to the pose the similarity penalty compares against
SIMILARITY_OBS_DIM = 3  # body-frame dx, dy and heading change since that pose


def encode_action(vx_cmd, yaw_rate_cmd, forward_speed):
    """(N, PREV_ACTION_DIM) state encoding of a command: a one-hot of the turn (none, left, right), then a
    one-hot of the nearest speed, since the tanh squash returns each speed only to within float error."""
    turn = torch.sign(yaw_rate_cmd)
    speeds = torch.tensor(SPEED_FRACTIONS, device=vx_cmd.device) * forward_speed
    speed = (vx_cmd.unsqueeze(-1) - speeds).abs().argmin(dim=-1)
    return torch.cat([torch.stack([turn == 0, turn > 0, turn < 0], dim=-1).float(),
                      torch.nn.functional.one_hot(speed, len(SPEED_FRACTIONS)).float()], dim=-1)


def arena_walls(width, device):
    """Centres and half extents, each (4, 2), of the arena's left, right, bottom and top walls. Every wall runs
    a wall thickness past both ends, so the corners overlap and no ray slips between two walls."""
    t, hx, hy = ARENA_WALL_THICKNESS, width / 2, ARENA_LENGTH / 2
    xy = torch.tensor([[-hx - t / 2, 0.0], [hx + t / 2, 0.0], [0.0, -hy - t / 2], [0.0, hy + t / 2]], device=device)
    half = torch.tensor([[t / 2, hy + t], [t / 2, hy + t], [hx + t, t / 2], [hx + t, t / 2]], device=device)
    return xy, half

# Episode outcomes, highest priority first, for a step that meets several conditions.
OUTCOMES = ("reached", "contact_crash", "out_of_bounds", "timed_out")


class DroneNav2DEnv:
    def __init__(self, num_envs: int, cfg: DQNConfig, device: str, num_obstacles: int = 0,
                 distance_mode: str = "ground_truth", k_nearest: int = DEFAULT_K_NEAREST):
        if not 0 <= num_obstacles <= MAX_OBSTACLES:
            raise ValueError(f"num_obstacles must be in [0, {MAX_OBSTACLES}], got {num_obstacles}")
        if distance_mode not in DISTANCE_MODES:
            raise ValueError(f"distance_mode must be one of {DISTANCE_MODES}, got {distance_mode!r}")
        if not 1 <= k_nearest <= MAX_OBSTACLES:
            raise ValueError(f"k_nearest must be in [1, {MAX_OBSTACLES}], got {k_nearest}")
        if cfg.progress_mode not in ("velocity", "distance"):
            raise ValueError(f"progress_mode must be velocity or distance, got {cfg.progress_mode!r}")
        if cfg.proximity_shape not in ("linear", "inverse_square"):
            raise ValueError(f"proximity_shape must be linear or inverse_square, got {cfg.proximity_shape!r}")
        if cfg.proximity_clearance not in ("true", "sensor"):
            raise ValueError(f"proximity_clearance must be true or sensor, got {cfg.proximity_clearance!r}")
        if cfg.proximity_clearance == "sensor" and distance_mode == "coords":
            raise ValueError("proximity_clearance sensor needs distance readings, which coords mode does not give")
        if cfg.obstacle_speed_max < 0:
            raise ValueError(f"obstacle_speed_max must be >= 0, got {cfg.obstacle_speed_max}")
        if not 0 <= cfg.obstacle_speed_min <= cfg.obstacle_speed_max:
            raise ValueError(f"obstacle_speed_min must be in [0, obstacle_speed_max], got {cfg.obstacle_speed_min}")
        if not 1 <= cfg.static_obstacles <= MAX_OBSTACLES:
            raise ValueError(f"static_obstacles must be in [1, {MAX_OBSTACLES}], got {cfg.static_obstacles}")
        if cfg.obstacle_layout not in OBSTACLE_LAYOUTS:
            raise ValueError(f"obstacle_layout must be one of {OBSTACLE_LAYOUTS}, got {cfg.obstacle_layout!r}")
        if cfg.obstacle_layout == "arena":
            # coords mode neither sees walls nor lets them hide anything, and in camera mode a camera within
            # NEAR_CLIP of a wall sees through it.
            if distance_mode != "ground_truth":
                raise ValueError(f"the arena layout needs distance_mode ground_truth, got {distance_mode!r}")
            if cfg.arena_width <= 2 * ARENA_SIDE_MARGIN:
                raise ValueError(f"arena_width must exceed {2 * ARENA_SIDE_MARGIN}, got {cfg.arena_width}")
            # Contact is tested at step ends, so a longer step could jump a wall and both contact margins.
            if cfg.max_xy_vel * DT >= ARENA_WALL_THICKNESS + 2 * DRONE_RADIUS:
                raise ValueError(f"max_xy_vel {cfg.max_xy_vel} could carry the drone through a wall in one step")
        self.num_envs = num_envs
        self.cfg = cfg
        self.device = device
        self.num_obstacles = num_obstacles
        self.distance_mode = distance_mode
        self.k_nearest = k_nearest
        # Networks are sized from this, not from cfg.state_dim, because coords mode changes it.
        if cfg.camera_count not in SECTORS_BY_CAMERA_COUNT:
            raise ValueError(f"camera_count must be 1 or 2, got {cfg.camera_count}")
        if cfg.camera_count != 2 and distance_mode != "ground_truth":
            raise ValueError("camera_count 1 is only implemented for distance_mode ground_truth")
        self.sectors = SECTORS_BY_CAMERA_COUNT[cfg.camera_count]
        self.num_readings = {"coords": 3 * k_nearest, "ground_truth": len(self.sectors), "camera": 3}[distance_mode]
        if cfg.action_history < 0:
            raise ValueError(f"action_history must be >= 0, got {cfg.action_history}")
        self.state_dim = (self.num_readings + PREV_ACTION_DIM * (1 + cfg.action_history)
                          + SIMILARITY_OBS_DIM + 2 + self._extra_obs_dim())
        # One-hot of the last turn (none, left, right) followed by a one-hot of the last speed,
        # all zeros on an episode's first step.
        self.prev_action = torch.zeros(num_envs, PREV_ACTION_DIM, device=device)
        # The cfg.action_history actions before prev_action, newest first, zeros before the episode had them.
        self.action_hist = torch.zeros(num_envs, PREV_ACTION_DIM * cfg.action_history, device=device)
        if cfg.attention_memory < 0:
            raise ValueError(f"attention_memory must be >= 0, got {cfg.attention_memory}")
        if cfg.gru_hidden < 0 or (cfg.gru_hidden and cfg.attention_memory < 1):
            raise ValueError(f"gru_hidden must be >= 0 and needs attention_memory >= 1, got {cfg.gru_hidden} "
                             f"and {cfg.attention_memory}")
        self.memory_steps = cfg.attention_memory
        self.token_dim = self.num_readings + self._extra_obs_dim() + PREV_ACTION_DIM + 1
        # Tokens of this episode's past steps, newest first, all zeros before the episode had them. They end the
        # state, after everything a subclass appends, so the current part is the state's first
        # state_dim - memory_steps * token_dim inputs.
        self.memory = torch.zeros(num_envs, self.memory_steps, self.token_dim, device=device)
        # What the latest _get_obs() showed, which record_action() files with the action chosen from it.
        self._features = torch.zeros(num_envs, self.token_dim - PREV_ACTION_DIM - 1, device=device)
        # The token the latest record_action() pushed, kept after a reset clears memory, so train_dqn.py can
        # file every step's token in the replay's TokenHistory.
        self.last_token = torch.zeros(num_envs, self.token_dim, device=device)
        self.state_dim += self.memory_steps * self.token_dim
        self.max_steps = int(EPISODE_LENGTH_S / DT)

        self.pos = torch.zeros(num_envs, 2, device=device)      # (N, 2) x,y
        self.yaw = torch.zeros(num_envs, device=device)          # (N,) radians
        self.target = torch.zeros(num_envs, 2, device=device)    # (N, 2)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        # Ring of the last SIMILARITY_WINDOW poses, slot step_count % SIMILARITY_WINDOW holding the pose SIMILARITY_WINDOW steps back.
        self.pose_hist_pos = torch.zeros(num_envs, SIMILARITY_WINDOW, 2, device=device)
        self.pose_hist_yaw = torch.zeros(num_envs, SIMILARITY_WINDOW, device=device)
        self.pose_similarity = torch.zeros(num_envs, device=device)
        # What the state shows of the pose SIMILARITY_WINDOW steps back, or of the start pose before then,
        # so the network can see the similarity penalty coming.
        self.pose_delta = torch.zeros(num_envs, SIMILARITY_OBS_DIM, device=device)

        self._circle_r = torch.tensor(CYLINDER_RADII, device=device)
        self._box_half = torch.tensor(BOX_HALF_EXTENTS, device=device).reshape(-1, 2)
        # Inactive obstacles are parked where the Isaac env parks them, far
        # beyond sensing range, so they never register in a reading.
        self._parked_xy = torch.stack([
            1000.0 + torch.arange(MAX_OBSTACLES, device=device, dtype=torch.float32),
            torch.full((MAX_OBSTACLES,), 1000.0, device=device),
        ], dim=-1)
        self.obstacle_xy = self._parked_xy.expand(num_envs, -1, -1).clone()  # (N, MAX_OBSTACLES, 2)
        # False for obstacles parked this episode, beyond num_obstacles or unplaceable.
        self.obstacle_active = torch.zeros(num_envs, MAX_OBSTACLES, dtype=torch.bool, device=device)
        # World-frame m/s, zero for static obstacles and for parked slots.
        self.obstacle_vel = torch.zeros(num_envs, MAX_OBSTACLES, 2, device=device)
        self.obstacle_moving = torch.zeros(num_envs, MAX_OBSTACLES, dtype=torch.bool, device=device)
        self._motion_gen = torch.Generator()
        self._motion_gen.manual_seed(cfg.obstacle_motion_seed)
        self.arena = cfg.obstacle_layout == "arena"
        if self.arena:
            self._wall_xy, self._wall_half = arena_walls(cfg.arena_width, device)
        else:
            self._wall_xy = self._wall_half = torch.zeros(0, 2, device=device)
        # False only when nothing can be seen or hit, which lets Stage 0 skip the geometry.
        self._has_geometry = num_obstacles > 0 or len(self._wall_half) > 0

    def _sample_positions(self, env_ids):
        n = len(env_ids)
        if self.arena:
            self._sample_arena_endpoints(env_ids)
        else:
            # Matches the real environment exactly: the drone starts near the
            # origin with only a small perturbation (uniform +/-1.0m), while
            # the TARGET is sampled across the full +/-5m box. Getting this
            # wrong (e.g. randomizing both drone and target across the same
            # +/-5m range) would give a different start-to-target distance
            # distribution than Isaac Lab's, making any comparison between the
            # two environments' q_sweep/margin results invalid.
            self.pos[env_ids] = torch.zeros(n, 2, device=self.device).uniform_(-1.0, 1.0)
            # Obstacles are drawn last, so a seeded Stage 0 run reproduces older runs.
            self.target[env_ids] = (torch.rand(n, 2, device=self.device) * 2 - 1) * TARGET_POS_RANGE
        self.yaw[env_ids] = torch.rand(n, device=self.device) * 2 * math.pi - math.pi
        self.step_count[env_ids] = 0
        self.prev_action[env_ids] = 0.0
        self.action_hist[env_ids] = 0.0
        self.memory[env_ids] = 0.0
        self.pose_hist_pos[env_ids] = self.pos[env_ids].unsqueeze(1)
        self.pose_hist_yaw[env_ids] = self.yaw[env_ids].unsqueeze(1)
        self.pose_similarity[env_ids] = 0.0
        self.pose_delta[env_ids] = 0.0
        if self.num_obstacles > 0:
            # The arena's layers keep the target at least 2 * ARENA_GAP + ARENA_BAND_DEPTH from the start.
            if not self.arena:
                near = (self.target[env_ids] - self.pos[env_ids]).norm(dim=-1) < MIN_START_TARGET_DIST
                while near.any():
                    ids = env_ids[near]
                    self.target[ids] = (torch.rand(len(ids), 2, device=self.device) * 2 - 1) * TARGET_POS_RANGE
                    near[near.clone()] = (self.target[ids] - self.pos[ids]).norm(dim=-1) < MIN_START_TARGET_DIST
            self._sample_obstacles(env_ids)

    def _sample_arena_endpoints(self, env_ids):
        """Start and target uniform over their layers, ARENA_SIDE_MARGIN clear of the side walls."""
        n, half_x = len(env_ids), self.cfg.arena_width / 2 - ARENA_SIDE_MARGIN
        for points, (lo, hi) in ((self.pos, ARENA_START_Y), (self.target, ARENA_TARGET_Y)):
            u = torch.rand(n, 2, device=self.device)
            points[env_ids] = torch.stack([(u[:, 0] * 2 - 1) * half_x, lo + u[:, 1] * (hi - lo)], dim=-1)

    def _sample_obstacles(self, env_ids):
        place = self._place_arena_obstacles if self.arena else self._place_box_obstacles
        active = place(env_ids)
        self.obstacle_active[env_ids] = active
        self._draw_obstacle_motion(env_ids, active)

    def _place_arena_obstacles(self, env_ids):
        """Centres uniform over the band's full width, so they may overlap each other and the side walls, with
        obstacle 0 on the stretch of the start-target segment inside the band, within OBSTACLE_RADIUS of it
        sideways. Every slot is placed. Returns the (n, MAX_OBSTACLES) active mask."""
        n, k, dev = len(env_ids), self.num_obstacles, self.device
        start, tgt = self.pos[env_ids], self.target[env_ids]
        u = torch.rand(n, k, 2, device=dev)
        lo, hi = ARENA_BAND_Y
        xy = torch.stack([(u[..., 0] * 2 - 1) * self.cfg.arena_width / 2, lo + u[..., 1] * (hi - lo)], dim=-1)
        seg = tgt - start
        perp = torch.stack([-seg[:, 1], seg[:, 0]], dim=-1) / seg.norm(dim=-1, keepdim=True)
        # The start lies below the band and the target above it, so seg[:, 1] > 0.
        f_lo, f_hi = (lo - start[:, 1]) / seg[:, 1], (hi - start[:, 1]) / seg[:, 1]
        along = f_lo + torch.rand(n, device=dev) * (f_hi - f_lo)
        lateral = (torch.rand(n, device=dev) * 2 - 1) * OBSTACLE_RADIUS
        xy[:, 0] = start + seg * along[:, None] + perp * lateral[:, None]
        self.obstacle_xy[env_ids] = self._parked_xy
        self.obstacle_xy[env_ids, :k] = xy
        active = torch.zeros(n, MAX_OBSTACLES, dtype=torch.bool, device=dev)
        active[:, :k] = True
        return active

    def _place_box_obstacles(self, env_ids):
        """Rejection-sample the active obstacle centers as commit 1643e0e does.
        A center must lie START_KEEPOUT from the start and TARGET_KEEPOUT from the
        target. Obstacle 0 is drawn on the middle half of the start-target segment,
        within OBSTACLE_RADIUS of it sideways, and only where it clears both keepouts,
        so with MIN_START_TARGET_DIST it is always placed. Another slot that fails every
        attempt stays parked, so an episode can have fewer than num_obstacles obstacles.
        Returns the (n, MAX_OBSTACLES) active mask."""
        n, k, dev = len(env_ids), self.num_obstacles, self.device
        start, tgt = self.pos[env_ids], self.target[env_ids]
        seg = tgt - start
        length = seg.norm(dim=-1).clamp(min=1e-6)
        perp = torch.stack([-seg[:, 1], seg[:, 0]], dim=-1) / length[:, None]
        out = self._parked_xy[:k].expand(n, -1, -1).clone()
        todo = torch.ones(n, k, dtype=torch.bool, device=dev)
        for _ in range(PLACEMENT_ATTEMPTS):
            cand = (torch.rand(n, k, 2, device=dev) * 2 - 1) * TARGET_POS_RANGE
            lateral = (torch.rand(n, device=dev) * 2 - 1) * OBSTACLE_RADIUS
            # The stretch of the segment, at this sideways offset, that clears both keepouts.
            # The small margin keeps a point at the very edge from failing the >= test by rounding.
            lo = ((START_KEEPOUT * 1.0001) ** 2 - lateral ** 2).sqrt() / length
            hi = 1 - ((TARGET_KEEPOUT * 1.0001) ** 2 - lateral ** 2).sqrt() / length
            lo, hi = lo.clamp(min=0.25), hi.clamp(max=0.75)
            along = lo + torch.rand(n, device=dev) * (hi - lo).clamp(min=0)
            cand[:, 0] = start + seg * along[:, None] + perp * lateral[:, None]
            ok = (((cand - start[:, None]).norm(dim=-1) >= START_KEEPOUT)
                  & ((cand - tgt[:, None]).norm(dim=-1) >= TARGET_KEEPOUT))
            out = torch.where((todo & ok)[..., None], cand, out)
            todo &= ~ok
            if not todo.any():
                break
        self.obstacle_xy[env_ids] = self._parked_xy
        self.obstacle_xy[env_ids, :k] = out
        active = torch.zeros(n, MAX_OBSTACLES, dtype=torch.bool, device=dev)
        active[:, :k] = ~todo
        return active

    def _draw_obstacle_motion(self, env_ids, active):
        n, k, dev = len(env_ids), self.num_obstacles, self.device
        self.obstacle_vel[env_ids] = 0.0
        self.obstacle_moving[env_ids] = False
        if self.obstacles_move and k > 1:
            lo, hi = self.cfg.obstacle_speed_min, self.cfg.obstacle_speed_max
            speed = lo + torch.rand(n, k - 1, generator=self._motion_gen) * (hi - lo)
            heading = torch.rand(n, k - 1, generator=self._motion_gen) * (2 * math.pi)
            vel = torch.stack([speed * torch.cos(heading), speed * torch.sin(heading)], dim=-1).to(dev)
            # Every slot draws, static ones included, so a moving slot gets the same velocity whatever
            # static_obstacles is.
            moving = active[:, 1:k].clone()
            moving[:, :self.cfg.static_obstacles - 1] = False
            self.obstacle_vel[env_ids, 1:k] = vel * moving[..., None]
            self.obstacle_moving[env_ids, 1:k] = moving

    @property
    def obstacles_move(self):
        return self.cfg.obstacle_speed_max > 0

    def _move_obstacles(self, dt):
        if self.obstacles_move:
            self.obstacle_xy += self.obstacle_vel * dt

    def _replace_departed_obstacles(self):
        """Replace every moving obstacle whose body is completely behind an arena wall by a new moving one whose
        centre lies OBSTACLE_RADIUS behind a uniformly random point of the walls' inner face, so it slides out
        of the wall. It starts REPLACEMENT_DRONE_KEEPOUT from the drone and TARGET_KEEPOUT from the target, and
        a slot with no such spot within PLACEMENT_ATTEMPTS draws stays behind the wall until the next step.
        The test is strict, so a replacement, which sits exactly on it and moves inward, never departs at once."""
        if not (self.arena and self.obstacles_move):
            return
        reach_x = self.cfg.arena_width / 2 + OBSTACLE_RADIUS
        reach_y = ARENA_LENGTH / 2 + OBSTACLE_RADIUS
        xy = self.obstacle_xy
        gone = self.obstacle_moving & ((xy[..., 0].abs() > reach_x) | (xy[..., 1].abs() > reach_y))
        if not gone.any():
            return
        env_idx, slot = gone.nonzero(as_tuple=True)
        todo = torch.ones(len(env_idx), dtype=torch.bool, device=self.device)
        for _ in range(PLACEMENT_ATTEMPTS):
            cand, vel = self._wall_entries(len(env_idx))
            ok = (todo & ((cand - self.pos[env_idx]).norm(dim=-1) >= REPLACEMENT_DRONE_KEEPOUT)
                  & ((cand - self.target[env_idx]).norm(dim=-1) >= TARGET_KEEPOUT))
            self.obstacle_xy[env_idx[ok], slot[ok]] = cand[ok]
            self.obstacle_vel[env_idx[ok], slot[ok]] = vel[ok]
            todo &= ~ok
            if not todo.any():
                break

    def _wall_entries(self, m):
        """m candidate (centres, velocities), each (m, 2), entering from behind a uniformly random point of the
        arena's inner face, drawn from _motion_gen. The heading is cosine-weighted about the inward normal, as
        for obstacles crossing that face from every direction at random, and the speed is uniform in
        [obstacle_speed_min, obstacle_speed_max]."""
        g, r = self._motion_gen, OBSTACLE_RADIUS
        width, length = self.cfg.arena_width, ARENA_LENGTH
        hx, hy = width / 2, length / 2
        # Arc length along the inner face, bottom, right, top, then left.
        s = torch.rand(m, generator=g) * 2 * (width + length)
        bottom = s < width
        right = (s >= width) & (s < width + length)
        top = (s >= width + length) & (s < 2 * width + length)
        left = s >= 2 * width + length
        x = torch.where(bottom, s - hx, torch.where(top, s - width - length - hx,
                        torch.where(right, torch.full_like(s, hx + r), torch.full_like(s, -hx - r))))
        y = torch.where(right, s - width - hy, torch.where(left, s - 2 * width - length - hy,
                        torch.where(bottom, torch.full_like(s, -hy - r), torch.full_like(s, hy + r))))
        inward = torch.stack([left.float() - right.float(), bottom.float() - top.float()], dim=-1)
        # The arcsine of a uniform draw on [-1, 1] has density proportional to the cosine.
        off = torch.asin(torch.rand(m, generator=g) * 2 - 1)
        lo, hi = self.cfg.obstacle_speed_min, self.cfg.obstacle_speed_max
        speed = lo + torch.rand(m, generator=g) * (hi - lo)
        c, sn = torch.cos(off), torch.sin(off)
        heading = torch.stack([inward[:, 0] * c - inward[:, 1] * sn, inward[:, 0] * sn + inward[:, 1] * c], dim=-1)
        return torch.stack([x, y], dim=-1).to(self.device), (heading * speed[:, None]).to(self.device)

    def _geometry(self):
        """(circle_xy, circle_r, box_xy, box_half) as obstacle_geometry.py takes them, the arena's walls
        appended to the boxes."""
        box_xy, box_half = self.obstacle_xy[:, NUM_CYLINDERS:], self._box_half
        if len(self._wall_half):
            box_xy = torch.cat([box_xy, self._wall_xy.expand(self.num_envs, -1, -1)], dim=1)
            box_half = torch.cat([box_half, self._wall_half])
        return self.obstacle_xy[:, :NUM_CYLINDERS], self._circle_r, box_xy, box_half

    def _surface_dist(self):
        """(N,) distance from the drone's centre to the nearest obstacle or wall surface."""
        if not self._has_geometry:
            return torch.full((self.num_envs,), math.inf, device=self.device)
        return obstacle_surface_distance(self.pos, *self._geometry())

    def _out_of_bounds(self, dist):
        # The arena's walls bound the flight, so only the box layout needs a distance limit.
        return (dist > OUT_OF_BOUNDS_DIST) & (not self.arena)

    def reset(self):
        env_ids = torch.arange(self.num_envs, device=self.device)
        self._sample_positions(env_ids)
        obs_dict, _dist = self._get_obs()  # discard dist here; step() re-derives it
        return obs_dict, {}

    def _get_obs(self, readings=None):
        """readings (N, num_readings), when given, stands in for the distance readings, which are then
        neither computed nor clamped to sensor_min_range."""
        state, dist, d = self._current_obs(readings)
        extra = self._extra_obs()
        state = torch.cat([state, extra], dim=-1)
        if self.memory_steps:
            self._features = torch.cat([d, extra], dim=-1)
            state = torch.cat([state, self.memory.flatten(start_dim=1)], dim=-1)
        return {"dqn_state": state}, dist

    def _extra_obs_dim(self):
        """Inputs a subclass appends to the state, which each memory token carries too. The base __init__ calls
        it before a subclass's __init__ body runs, so an override may read only self.cfg."""
        return 0

    def _extra_obs(self):
        """(N, _extra_obs_dim()) appended to the state after the base inputs."""
        return torch.zeros(self.num_envs, 0, device=self.device)

    def network_kwargs(self):
        """Keyword arguments QNetwork needs for this env's state beyond its size."""
        if not self.memory_steps:
            return {}
        kwargs = {"memory": MemoryLayout(self.state_dim - self.memory_steps * self.token_dim, self.memory_steps,
                                         self.token_dim)}
        if self.cfg.gru_hidden:
            kwargs["gru_hidden"] = self.cfg.gru_hidden
        return kwargs

    def _current_obs(self, readings):
        """(state before the extra inputs and memory tokens, distance to target, distance readings)."""
        rel = self.target - self.pos  # (N, 2) world-frame offset to target
        dist = torch.norm(rel, dim=-1)
        # Rotate the world-frame offset into the body frame to get dx, dy
        cos_yaw = torch.cos(self.yaw)
        sin_yaw = torch.sin(self.yaw)
        dx = rel[:, 0] * cos_yaw + rel[:, 1] * sin_yaw
        dy = -rel[:, 0] * sin_yaw + rel[:, 1] * cos_yaw

        obstacles = self._geometry()
        if readings is not None:
            d = readings
        elif self.distance_mode == "coords":
            if self.num_obstacles == 0:
                d = torch.zeros(self.num_envs, 3 * self.k_nearest, device=self.device)
            else:
                d = self._nearest_obstacle_points(obstacles)
        elif not self._has_geometry:
            # Every obstacle is parked and there are no walls, so either mode would return this, without
            # its cost on every Stage 0 step.
            d = torch.full((self.num_envs, self.num_readings), MAX_SENSE_RANGE, device=self.device)
        elif self.distance_mode == "ground_truth":
            d = obstacle_sector_distances(self.pos, self.yaw, *obstacles, SENSOR_HALF_FOV, MAX_SENSE_RANGE,
                                          sectors=self.sectors)
        else:
            d = camera_readings(self.pos, self.yaw, *obstacles)
        if readings is None and self.cfg.sensor_min_range > 0 and self.distance_mode != "coords":
            d = d.clamp(min=self.cfg.sensor_min_range)

        state = torch.cat([d, self.prev_action, self.action_hist, self.pose_delta, dx.unsqueeze(-1),
                           dy.unsqueeze(-1)], dim=-1)
        return state, dist, d

    def record_action(self, action):
        """Store a copy of the action just chosen as prev_action, moving the one it replaces into
        action_hist, and push the memory token of the step it was chosen at. Call once per decision,
        before the next _get_obs()."""
        if self.action_hist.shape[1]:
            self.action_hist = torch.cat([self.prev_action, self.action_hist[:, :-PREV_ACTION_DIM]], dim=-1)
        if self.memory_steps:
            self.last_token = torch.cat([self._features, action, torch.ones(self.num_envs, 1, device=self.device)],
                                        dim=-1)
            self.memory = torch.cat([self.last_token.unsqueeze(1), self.memory[:, :-1]], dim=1)
        self.prev_action = action.clone()

    def _nearest_obstacle_points(self, obstacles):
        """(N, 3 * k_nearest) coords-mode slots (sx, sy, visible), nearest first."""
        dist, bearing = _nearest_surface(self.pos, *obstacles)
        seen = self.obstacle_active & (dist <= MAX_SENSE_RANGE)
        dist = torch.where(seen, dist, torch.full_like(dist, float("inf")))
        near, idx = torch.topk(dist, self.k_nearest, dim=1, largest=False)
        visible = torch.isfinite(near)
        near = torch.where(visible, near, torch.zeros_like(near))
        rel_bearing = bearing.gather(1, idx) - self.yaw.unsqueeze(1)
        slots = torch.stack([near * torch.cos(rel_bearing), near * torch.sin(rel_bearing), visible.float()], dim=-1)
        return slots.reshape(self.num_envs, -1)

    def step(self, actions_continuous: torch.Tensor):
        """actions_continuous: (N, 3) raw [vx_raw, vz_raw, yaw_rate_raw],
        same format discrete_action_to_continuous() produces -- squashed
        through the SAME tanh formulas the real environment uses, so the
        physical vx/yaw_rate values match exactly."""
        vx_cmd = ((torch.tanh(actions_continuous[:, 0]) + 1.0) / 2.0) * self.cfg.max_xy_vel
        yaw_rate_cmd = torch.tanh(actions_continuous[:, 2]) * self.cfg.max_yaw_rate
        dist_before = torch.norm(self.target - self.pos, dim=-1)

        # Pure kinematic integration -- no thrust, no attitude dynamics.
        self.yaw = self.yaw + yaw_rate_cmd * DT
        self.yaw = torch.atan2(torch.sin(self.yaw), torch.cos(self.yaw))  # wrap to [-pi, pi]
        vx_world = vx_cmd * torch.cos(self.yaw)
        vy_world = vx_cmd * torch.sin(self.yaw)
        self.pos = self.pos + torch.stack([vx_world, vy_world], dim=-1) * DT
        self._move_obstacles(DT)
        self._replace_departed_obstacles()

        self.step_count += 1
        self._update_pose_similarity()
        self.record_action(encode_action(vx_cmd, yaw_rate_cmd, self.cfg.forward_speed))

        obs_dict, dist = self._get_obs()
        reached = dist < REACHED_THRESHOLD
        out_of_bounds = self._out_of_bounds(dist)
        timed_out = self.step_count >= self.max_steps
        # The only crash is obstacle contact (no ground, no attitude to lose), so
        # Stage 0 cannot crash. Contact is tested after the move, which cannot
        # tunnel through an obstacle because a step is at most max_xy_vel * DT
        # (0.25 m by default) plus the obstacle's own obstacle_speed_max * DT,
        # thinner than any obstacle's 1 m diameter while obstacle_speed_max < 7.5.
        # A wall is thinner, but a pass through it would have to cross
        # ARENA_WALL_THICKNESS + 2 * DRONE_RADIUS in one step, which
        # the constructor rules out.
        surface_dist = self._surface_dist()
        crashed = surface_dist < DRONE_RADIUS

        terminated = reached | crashed
        truncated = out_of_bounds | timed_out

        # Named like the Isaac env's flags. last_outcomes() and trace_2d.py read them.
        self._last_reached_flag = reached
        self._last_ground_crash = torch.zeros_like(reached)
        self._last_any_contact = crashed
        self._last_out_of_bounds = out_of_bounds

        sensor_dist = obs_dict["dqn_state"][:, :self.num_readings].min(dim=-1).values
        reward, self.last_reward_breakdown = self._compute_reward(
            dist, actions_continuous, reached, crashed, vx_signed=vx_cmd, surface_dist=surface_dist,
            sensor_dist=sensor_dist, dist_before=dist_before, return_breakdown=True)

        # The episode's true last state, which the resample below overwrites
        # for every env that just finished.
        self.pre_reset_state = {
            "pos": self.pos.clone(), "yaw": self.yaw.clone(), "target": self.target.clone(),
            "obstacle_xy": self.obstacle_xy.clone(), "obstacle_active": self.obstacle_active.clone(),
            "obstacle_vel": self.obstacle_vel.clone(),
        }
        done = terminated | truncated
        reset_obs = obs_dict
        if done.any():
            done_idx = done.nonzero(as_tuple=True)[0]
            self._sample_positions(done_idx)
            reset_obs, _ = self._get_obs()

        # For a finished env obs_dict still shows the episode that just ended;
        # choose the next action from info["reset_obs"] (post-resample).
        return obs_dict, reward, terminated, truncated, {"reset_obs": reset_obs}

    def _update_pose_similarity(self):
        """Compare the pose just reached with the one SIMILARITY_WINDOW steps back, 1 for the same
        position and heading, then store the current pose in its slot."""
        rows = torch.arange(self.num_envs, device=self.device)
        slot = self.step_count % SIMILARITY_WINDOW
        offset = self.pos - self.pose_hist_pos[rows, slot]
        moved = offset.norm(dim=-1)
        turned = self.yaw - self.pose_hist_yaw[rows, slot]
        cos_yaw, sin_yaw = torch.cos(self.yaw), torch.sin(self.yaw)
        self.pose_delta = torch.stack([offset[:, 0] * cos_yaw + offset[:, 1] * sin_yaw,
                                        -offset[:, 0] * sin_yaw + offset[:, 1] * cos_yaw,
                                        torch.atan2(torch.sin(turned), torch.cos(turned))], dim=-1)
        similarity = torch.exp(-moved / self.SIMILARITY_POS_SCALE - self.pose_delta[:, 2].abs() / self.SIMILARITY_YAW_SCALE)
        # Steps before SIMILARITY_WINDOW have no pose that far back, their slots still hold the start pose.
        self.pose_similarity = torch.where(self.step_count >= SIMILARITY_WINDOW, similarity, torch.zeros_like(similarity))
        self.pose_hist_pos[rows, slot] = self.pos
        self.pose_hist_yaw[rows, slot] = self.yaw

    def last_outcomes(self):
        """One OUTCOMES name per env for the latest step(). Only meaningful
        for envs whose episode ended on that step."""
        flags = torch.stack([
            self._last_reached_flag, self._last_any_contact, self._last_out_of_bounds,
            torch.ones_like(self._last_reached_flag),  # timed_out, the remaining way to end
        ], dim=-1)
        # argmax returns the first True, so OUTCOMES order is the priority order.
        return [OUTCOMES[i] for i in flags.int().argmax(dim=-1).tolist()]

    # Standing still forever costs about -15 discounted at gamma 0.98, still above the -50 crash.
    SIMILARITY_PENALTY = -0.3
    # Metres of travel over SIMILARITY_WINDOW steps that cut the similarity to 1/e. The slowest speed covers
    # 0.15 m in that time, so crawling forward keeps about 5% of the penalty.
    SIMILARITY_POS_SCALE = 0.05
    # Radians of heading change over SIMILARITY_WINDOW steps that cut the similarity to 1/e. Steepest at no
    # change, so one 0.08 rad turn step already drops it to 0.67, while (1 + cos) / 2 was flat there and a
    # stopped drone swinging left and right saw almost no gain from turning one way.
    SIMILARITY_YAW_SCALE = 0.2

    def _compute_reward(self, dist, actions_continuous, reached, crashed,
                         vx_signed=None, surface_dist=None, sensor_dist=None, return_breakdown=False, dist_before=None):
        """Redesigned reward, replacing the additive rew_distance +
        rew_yaw_aligned + rew_action_rate combination (which had two
        separate, independently-farmable exploits diagnosed via
        trace_2d.py: reward for facing the target while not moving, and
        reward for being close while not making progress).

        Following an established pattern from mobile-robot navigation
        literature (e.g. Sathyamoorthy et al.-style designs; see also
        RUMOR, arXiv:2404.16672), the per-step shaping reward is now a
        SINGLE multiplicative term: signed forward velocity times the
        cosine of the heading error. This is structurally exploit-proof
        for the "loiter while facing the target" failure mode: turning in
        place has v=0, which zeroes the ENTIRE term regardless of how
        well-aligned the heading is -- there is no separate "heading
        credit" to bank independently of actually moving. rew_action_rate
        is also removed: with turning contributing nothing on its own,
        there's no longer an incentive to flip-flop between actions, so
        the smoothness penalty that existed specifically to suppress that
        is no longer needed.

        This describes progress_mode "velocity". "distance" pays the drop in target distance instead, and
        turning in place still pays 0 there.
        """
        if vx_signed is None:
            # vx_signed: the commanded forward speed for this step
            # (0 for turn actions, forward_speed for the forward action).
            # Callers that already computed vx_cmd in step() should pass
            # it in directly rather than re-deriving it here.
            vx_signed = ((torch.tanh(actions_continuous[:, 0]) + 1.0) / 2.0) * self.cfg.max_xy_vel

        rel = self.target - self.pos
        cos_yaw = torch.cos(self.yaw)
        sin_yaw = torch.sin(self.yaw)
        dx = rel[:, 0] * cos_yaw + rel[:, 1] * sin_yaw
        horiz_dist = torch.norm(rel, dim=-1).clamp(min=1e-6)
        yaw_cos = dx / horiz_dist

        # REVERTED from yaw_cos**3 (v4): that change reduced reached-rate
        # from 29.0% to 8.0% and made trajectories markedly worse overall,
        # not just at the near-target orbiting case it targeted -- likely
        # because cubing suppresses reward too aggressively across the
        # WHOLE range (e.g. yaw_cos=0.5 -> 0.125, a 4x reduction), not just
        # near yaw_cos=1, which hurt early-training learning of basic
        # "which way to turn" before alignment is even close. Back to
        # linear pending a properly isolated test of the actual mechanism
        # behind the near-target orbiting (hypothesis: turn action's fixed
        # angular step size, not reward shape, prevents settling exactly
        # at zero heading error -- see test_turn_granularity.py).
        if self.cfg.progress_mode == "distance":
            rew_progress = (dist_before - dist) * self.cfg.progress_weight / DT
        else:
            rew_progress = vx_signed * yaw_cos * self.cfg.progress_weight
        rew_reached = reached.float() * 100.0
        rew_crashed = crashed.float() * -50.0
        # surface_dist and the ground_truth readings are measured from the drone's center, so contact is at DRONE_RADIUS, not 0.
        # Camera readings start at the camera mounts, so sensor clearance is only approximate in that mode.
        center_dist = sensor_dist if self.cfg.proximity_clearance == "sensor" else surface_dist
        if center_dist is None or self.cfg.proximity_penalty == 0:
            rew_proximity = torch.zeros_like(rew_progress)
        else:
            clearance = center_dist - DRONE_RADIUS
            margin = self.cfg.proximity_margin
            if self.cfg.proximity_shape == "linear":
                closeness = (1 - clearance / margin).clamp(0, 1)
            else:
                c = clearance.clamp(min=self.cfg.proximity_min_clearance)
                closeness = (1 / c ** 2 - 1 / margin ** 2).clamp(min=0)
            rew_proximity = -self.cfg.proximity_penalty * closeness
            if self.cfg.proximity_travel_ref > 0:
                rew_proximity = rew_proximity * vx_signed * DT / self.cfg.proximity_travel_ref

        rew_similarity = self.pose_similarity * self.SIMILARITY_PENALTY

        total = rew_progress + rew_reached + rew_crashed + rew_similarity + rew_proximity
        if return_breakdown:
            return total, {
                "rew_progress": rew_progress, "rew_reached": rew_reached,
                "rew_crashed": rew_crashed, "rew_similarity": rew_similarity, "rew_proximity": rew_proximity,
                "yaw_cos": yaw_cos, "vx_signed": vx_signed,
            }
        return total

    @property
    def unwrapped(self):
        return self


def add_env_args(parser):
    """The obstacle and distance-input options every 2D script takes."""
    parser.add_argument("--num_obstacles", type=int, default=0,
                        help=f"active obstacles per episode, 0 (Stage 0, pure navigation) to {MAX_OBSTACLES}")
    parser.add_argument("--distance_mode", choices=DISTANCE_MODES, default="ground_truth",
                        help="obstacle inputs, exact sector distances, emulated depth cameras, "
                             "or nearest-surface-point coordinates")
    parser.add_argument("--k_nearest", type=int, default=DEFAULT_K_NEAREST,
                        help="obstacle slots in the state, coords mode only")


def inertia_enabled(cfg):
    return (cfg.inertia_tau_max > 0 or cfg.inertia_accel_max > 0 or cfg.inertia_delay_max > 0
            or bool(cfg.obs_velocity))


def env_from_args(args, num_envs, cfg, device):
    cls = InertialDroneNav2DEnv if inertia_enabled(cfg) else DroneNav2DEnv
    return cls(num_envs=num_envs, cfg=cfg, device=device, num_obstacles=args.num_obstacles,
               distance_mode=args.distance_mode, k_nearest=args.k_nearest)


class InertialDroneNav2DEnv(DroneNav2DEnv):
    """DroneNav2DEnv whose drone cannot follow its commands at once.

    Per substep of DT / inertia_substeps: the yaw rate is the applied command; the world-frame velocity
    vector moves toward speed * heading by a fraction dt / tau, its change capped at accel * dt, so the drone
    keeps its momentum and slides outward in a turn; the position integrates that velocity; contact is
    checked, and a drone that touches an obstacle stops there. The command applied is the one chosen delay
    decisions earlier, hover (zeros) before then. Each episode starts at rest and draws tau, accel and delay
    from the config ranges. With every range at 0 and inertia_substeps 1 the motion is exactly the parent's.

    Everything after the move mirrors DroneNav2DEnv.step() of commit 6ea51cf. The state still shows the
    command the policy chose, and, with obs_velocity, the actual body-frame velocity as two more inputs.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c, n, dev = self.cfg, self.num_envs, self.device
        if not (0 <= c.inertia_tau_min <= c.inertia_tau_max and 0 <= c.inertia_accel_min <= c.inertia_accel_max
                and 0 <= c.inertia_delay_min <= c.inertia_delay_max and c.inertia_substeps >= 1):
            raise ValueError("inertia ranges need 0 <= min <= max and inertia_substeps >= 1")
        if c.inertia_accel_max > 0 and c.inertia_accel_min == 0:
            raise ValueError("inertia_accel_min must be > 0 when an acceleration cap is set")
        self.substeps = c.inertia_substeps
        self.max_delay = c.inertia_delay_max
        self._gen = torch.Generator()
        self._gen.manual_seed(c.inertia_seed)
        self.vel = torch.zeros(n, 2, device=dev)
        self.cmd_buf = torch.zeros(n, self.max_delay, 2, device=dev)  # (speed, yaw rate) not yet applied, oldest first
        self.tau = torch.zeros(n, device=dev)
        self.accel = torch.full((n,), math.inf, device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self._draw_dynamics(torch.arange(n, device=dev))

    def _draw_dynamics(self, env_ids):
        c, k = self.cfg, len(env_ids)
        u = lambda lo, hi: (lo + (hi - lo) * torch.rand(k, generator=self._gen)).to(self.device)
        self.tau[env_ids] = u(c.inertia_tau_min, c.inertia_tau_max)
        accel = u(c.inertia_accel_min, c.inertia_accel_max)
        self.accel[env_ids] = accel if c.inertia_accel_max > 0 else torch.full_like(accel, math.inf)
        self.delay[env_ids] = torch.randint(c.inertia_delay_min, c.inertia_delay_max + 1, (k,),
                                            generator=self._gen).to(self.device)

    def _sample_positions(self, env_ids):
        super()._sample_positions(env_ids)
        if hasattr(self, "vel"):  # not yet while the parent's __init__ runs
            self.vel[env_ids] = 0.0
            self.cmd_buf[env_ids] = 0.0
            self._draw_dynamics(env_ids)

    def _extra_obs_dim(self):
        return 2 if self.cfg.obs_velocity else 0

    def _extra_obs(self):
        if not self.cfg.obs_velocity:
            return super()._extra_obs()
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        return torch.stack([self.vel[:, 0] * c + self.vel[:, 1] * s, -self.vel[:, 0] * s + self.vel[:, 1] * c], dim=-1)

    def step(self, actions_continuous: torch.Tensor):
        vx_cmd = ((torch.tanh(actions_continuous[:, 0]) + 1.0) / 2.0) * self.cfg.max_xy_vel
        yaw_rate_cmd = torch.tanh(actions_continuous[:, 2]) * self.cfg.max_yaw_rate
        pos_before = self.pos.clone()
        dist_before = torch.norm(self.target - self.pos, dim=-1)

        rows = torch.arange(self.num_envs, device=self.device)
        full = torch.cat([self.cmd_buf, torch.stack([vx_cmd, yaw_rate_cmd], dim=-1)[:, None]], dim=1)
        applied = full[rows, self.max_delay - self.delay]
        self.cmd_buf = full[:, 1:]
        v_app, w_app = applied[:, 0], applied[:, 1]

        dts = DT / self.substeps
        k_v = torch.where(self.tau > 0, (dts / self.tau.clamp(min=1e-9)).clamp(max=1.0), torch.ones_like(self.tau))
        cap = (self.accel * dts)[:, None]
        contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        hit_speed = torch.zeros(self.num_envs, device=self.device)
        for _ in range(self.substeps):
            live = ~contact
            new_yaw = self.yaw + w_app * dts
            self.yaw = torch.where(live, torch.atan2(torch.sin(new_yaw), torch.cos(new_yaw)), self.yaw)
            v_target = torch.stack([v_app * torch.cos(self.yaw), v_app * torch.sin(self.yaw)], dim=-1)
            dv = (v_target - self.vel) * k_v[:, None]
            dv = dv * (cap / dv.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1.0)
            self.vel = torch.where(live[:, None], self.vel + dv, self.vel)
            self.pos = torch.where(live[:, None], self.pos + self.vel * dts, self.pos)
            self._move_obstacles(dts)
            new_contact = live & (self._surface_dist() < DRONE_RADIUS)
            hit_speed = torch.where(new_contact, self.vel.norm(dim=-1), hit_speed)
            contact |= new_contact
        self._replace_departed_obstacles()

        # ---- as in DroneNav2DEnv.step() ----
        self.step_count += 1
        self._update_pose_similarity()
        self.record_action(encode_action(vx_cmd, yaw_rate_cmd, self.cfg.forward_speed))

        obs_dict, dist = self._get_obs()
        reached = dist < REACHED_THRESHOLD
        out_of_bounds = self._out_of_bounds(dist)
        timed_out = self.step_count >= self.max_steps
        surface_dist = self._surface_dist()
        crashed = contact | (surface_dist < DRONE_RADIUS)
        terminated = reached | crashed
        truncated = out_of_bounds | timed_out
        self._last_reached_flag = reached
        self._last_ground_crash = torch.zeros_like(reached)
        self._last_any_contact = crashed
        self._last_out_of_bounds = out_of_bounds

        sensor_dist = obs_dict["dqn_state"][:, :self.num_readings].min(dim=-1).values
        # The distance actually travelled, not the command, scales the proximity penalty (proximity_travel_ref).
        travel_speed = (self.pos - pos_before).norm(dim=-1) / DT
        reward, self.last_reward_breakdown = self._compute_reward(
            dist, actions_continuous, reached, crashed, vx_signed=travel_speed, surface_dist=surface_dist,
            sensor_dist=sensor_dist, dist_before=dist_before, return_breakdown=True)

        self.pre_reset_state = {
            "pos": self.pos.clone(), "yaw": self.yaw.clone(), "target": self.target.clone(),
            "obstacle_xy": self.obstacle_xy.clone(), "obstacle_active": self.obstacle_active.clone(),
            "speed": torch.where(contact, hit_speed, self.vel.norm(dim=-1)),
            "obstacle_vel": self.obstacle_vel.clone(),
        }
        done = terminated | truncated
        reset_obs = obs_dict
        if done.any():
            self._sample_positions(done.nonzero(as_tuple=True)[0])
            reset_obs, _ = self._get_obs()
        return obs_dict, reward, terminated, truncated, {"reset_obs": reset_obs}
