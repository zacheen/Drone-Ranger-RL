"""
Tests for the walled arena layout of dqn_2d_env.py (obstacle_layout "arena"). Runs as a plain script, no pytest:

    python test_arena_layout.py
"""
import math

import torch

import dqn_2d_env as E
from dqn_config import DQNConfig

PLAIN = dict(inertia_tau_min=0.0, inertia_tau_max=0.0, inertia_accel_min=0.0, inertia_accel_max=0.0,
             inertia_delay_min=0, inertia_delay_max=0, obs_velocity=0)
ARENA = dict(obstacle_layout="arena", static_obstacles=3, obstacle_speed_min=0.2, obstacle_speed_max=1.0)
HX, HY, R = 4.5, E.ARENA_LENGTH / 2, E.OBSTACLE_RADIUS


def make_env(n, num_obstacles=8, distance_mode="ground_truth", **kw):
    cfg = DQNConfig(**{**PLAIN, **ARENA, "sensor_min_range": 0.0, **kw})
    env = E.DroneNav2DEnv(num_envs=n, cfg=cfg, device="cpu", num_obstacles=num_obstacles, distance_mode=distance_mode)
    env.reset()
    return env


def test_reset_layers():
    torch.manual_seed(0)
    env = make_env(4000)
    x_lim = HX - E.ARENA_SIDE_MARGIN
    for points, (lo, hi) in ((env.pos, E.ARENA_START_Y), (env.target, E.ARENA_TARGET_Y)):
        assert (points[:, 0].abs() <= x_lim).all() and (points[:, 1] >= lo).all() and (points[:, 1] <= hi).all()
    xy = env.obstacle_xy[:, :8]
    assert env.obstacle_active[:, :8].all()
    assert (xy[:, 1:, 0].abs() <= HX).all()
    assert (xy[:, 1:, 1] >= E.ARENA_BAND_Y[0]).all() and (xy[:, 1:, 1] <= E.ARENA_BAND_Y[1]).all()
    # Obstacle 0 lies within R of the start-target line, and its foot on the line is inside the band.
    seg = env.target - env.pos
    unit = seg / seg.norm(dim=-1, keepdim=True)
    rel = xy[:, 0] - env.pos
    along = (rel * unit).sum(-1)
    side = rel[:, 0] * unit[:, 1] - rel[:, 1] * unit[:, 0]
    foot_y = env.pos[:, 1] + unit[:, 1] * along
    assert (side.abs() <= R + 1e-5).all()
    assert (foot_y >= E.ARENA_BAND_Y[0] - 1e-4).all() and (foot_y <= E.ARENA_BAND_Y[1] + 1e-4).all()
    assert ((xy - env.pos[:, None]).norm(dim=-1) >= E.ARENA_GAP - 1e-5).all(), "an obstacle starts inside the gap"
    speed = env.obstacle_vel[:, :8].norm(dim=-1)
    assert (speed[:, :3] == 0).all() and not env.obstacle_moving[:, :3].any()
    assert env.obstacle_moving[:, 3:8].all()
    assert (speed[:, 3:8] >= 0.2 - 1e-6).all() and (speed[:, 3:8] <= 1.0 + 1e-6).all()
    print("  reset: start, band and target layers, obstacle 0 on the line, 3 static, the rest 0.2-1 m/s")


def test_walls_seen_and_hit_with_no_obstacles():
    env = make_env(3, num_obstacles=0)
    env.pos[:] = torch.tensor([[0.0, -HY + 1.5], [HX - 1.0, 0.0], [0.0, -HY + 0.35]])
    env.yaw[:] = torch.tensor([-math.pi / 2, 0.0, -math.pi / 2])
    d = env._get_obs()[0]["dqn_state"][:, :env.num_readings]
    assert math.isclose(d[0, 2].item(), 1.5, abs_tol=1e-5) and math.isclose(d[1, 2].item(), 1.0, abs_tol=1e-5), d
    action = torch.tensor([[10.0, 0.0, 0.0]] * 3)  # 2.5 m/s straight ahead
    _, _, terminated, _, _ = env.step(action)
    assert terminated.tolist() == [False, False, True], terminated
    assert env.last_outcomes()[2] == "contact_crash"
    print("  walls with no obstacles: read at their true distance, and flying into one is a crash")


def _behind_walls(n, k, gen):
    """(n, k, 2) centres more than R + 0.05 behind some wall face, corners included."""
    out = torch.empty(n, k, 2)
    todo = torch.ones(n, k, dtype=torch.bool)
    while todo.any():
        cand = (torch.rand(n, k, 2, generator=gen) * 2 - 1) * torch.tensor([HX + 2.0, HY + 2.0])
        ok = todo & ((cand[..., 0].abs() > HX + R + 0.05) | (cand[..., 1].abs() > HY + R + 0.05))
        out[ok] = cand[ok]
        todo &= ~ok
    return out


def test_walls_hide_what_is_behind_them():
    gen = torch.Generator().manual_seed(4)
    for cameras in (1, 2, 5):
        n = 2000
        env = make_env(n, camera_count=cameras)
        env.pos[:] = (torch.rand(n, 2, generator=gen) * 2 - 1) * torch.tensor([HX - 0.3, HY - 0.3])
        env.yaw[:] = torch.rand(n, generator=gen) * 2 * math.pi - math.pi
        env.obstacle_xy[:] = env._parked_xy
        bare = env._get_obs()[0]["dqn_state"][:, :env.num_readings]
        env.obstacle_xy[:, :8] = _behind_walls(n, 8, gen)
        hidden = env._get_obs()[0]["dqn_state"][:, :env.num_readings]
        assert torch.allclose(bare, hidden, atol=1e-5), (cameras, (bare - hidden).abs().max())
    print("  obstacles behind a wall, corners included, change no reading with one camera, two or five")


def test_all_around_view():
    gen = torch.Generator().manual_seed(5)
    n = 2000
    one, five = make_env(n, camera_count=1), make_env(n, camera_count=5)
    assert five.num_readings == 5 * E.CAMERA_BINS
    one.pos[:] = (torch.rand(n, 2, generator=gen) * 2 - 1) * torch.tensor([HX - 0.3, HY - 0.3])
    one.yaw[:] = torch.rand(n, generator=gen) * 2 * math.pi - math.pi
    five.pos[:], five.yaw[:], five.obstacle_xy[:] = one.pos, one.yaw, one.obstacle_xy
    front = one._get_obs()[0]["dqn_state"][:, :one.num_readings]
    assert torch.equal(front, five._get_obs()[0]["dqn_state"][:, :E.CAMERA_BINS])
    # One obstacle at a random bearing, its surface 1.5 m from the drone and the walls 2 m or more away, is seen by
    # the five cameras from any bearing, and by the single camera only within its half view.
    for env in (one, five):
        env.pos[:] = 0.0
        env.obstacle_xy[:] = env._parked_xy
    bearing = (torch.rand(n, generator=gen) * 2 - 1) * math.pi
    rel = bearing - one.yaw
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    for env in (one, five):
        env.obstacle_xy[:, 0] = 2.0 * torch.stack([torch.cos(bearing), torch.sin(bearing)], dim=-1)
    near_one = one._get_obs()[0]["dqn_state"][:, :one.num_readings].amin(dim=1)
    near_five = five._get_obs()[0]["dqn_state"][:, :five.num_readings].amin(dim=1)
    assert torch.allclose(near_five, torch.full_like(near_five, 1.5), atol=1e-4), near_five.max()
    outside = rel.abs() > E.SENSOR_HALF_FOV + math.asin(R / 2.0) + 1e-3
    assert outside.any() and (near_one[outside] > 1.9).all()
    print("  five cameras keep the single camera's readings first and see an obstacle at any bearing, "
          "which the single camera misses outside its view")


def test_replacement():
    torch.manual_seed(1)
    env = make_env(64)
    env.pos[:] = torch.tensor([HX - 1.0, 0.0])  # the drone near the right wall, so the keepout matters
    before = env.obstacle_xy.clone()
    env.obstacle_xy[:, 1] = torch.tensor([HX + R + 0.3, 0.0])  # static, behind the right wall
    env.obstacle_xy[:, 3] = torch.tensor([HX + R + 0.01, 0.5])  # moving, just past the threshold
    env.obstacle_xy[:, 4] = torch.tensor([0.0, -HY - R])  # moving, exactly on the threshold
    rng = torch.get_rng_state()
    env._replace_departed_obstacles()
    assert torch.equal(rng, torch.get_rng_state()), "replacement drew from the global generator"
    assert (env.obstacle_xy[:, 1] == torch.tensor([HX + R + 0.3, 0.0])).all(), "a static obstacle was replaced"
    assert (env.obstacle_xy[:, 4] == torch.tensor([0.0, -HY - R])).all(), "the threshold is not strict"
    for slot in (0, 2, 5, 6, 7):
        assert torch.equal(env.obstacle_xy[:, slot], before[:, slot])
    new, vel = env.obstacle_xy[:, 3], env.obstacle_vel[:, 3]
    on_side = (new[:, 0].abs() - (HX + R)).abs() < 1e-5
    on_end = (new[:, 1].abs() - (HY + R)).abs() < 1e-5
    assert (on_side ^ on_end).all(), new
    inward = torch.where(on_side, -torch.sign(new[:, 0]) * vel[:, 0], -torch.sign(new[:, 1]) * vel[:, 1])
    assert (inward > 0).all()
    assert (vel.norm(dim=-1) >= 0.2 - 1e-6).all() and (vel.norm(dim=-1) <= 1.0 + 1e-6).all()
    assert ((new - env.pos).norm(dim=-1) >= E.REPLACEMENT_DRONE_KEEPOUT).all()
    assert ((new - env.target).norm(dim=-1) >= E.TARGET_KEEPOUT).all()
    env._move_obstacles(E.DT)
    moved = env.obstacle_xy[:, 3].clone()
    env._replace_departed_obstacles()
    assert torch.equal(env.obstacle_xy[:, 3], moved), "a replacement departed again at once"
    print("  replacement: only moving obstacles past the strict threshold, behind a wall, moving inward, clear of drone and target")


def test_obstacles_stay_inside_all_episode():
    torch.manual_seed(2)
    n = 512
    cfg = DQNConfig(**{**ARENA})
    env = E.InertialDroneNav2DEnv(num_envs=n, cfg=cfg, device="cpu", num_obstacles=8)
    env.reset()
    gen = torch.Generator().manual_seed(3)
    inside_counts = []
    for _ in range(600):
        env.step(torch.randn(n, 3, generator=gen) * 2)
        xy = env.obstacle_xy
        beyond = (xy[..., 0].abs() > HX + R) | (xy[..., 1].abs() > HY + R)
        assert not (beyond & env.obstacle_moving).any(), "a moving obstacle stayed behind a wall"
        inside = (xy[..., 0].abs() < HX) & (xy[..., 1].abs() < HY) & env.obstacle_active
        inside_counts.append(inside.sum(1).float().mean().item())
    assert min(inside_counts[300:]) > 6.0, min(inside_counts[300:])
    print(f"  600 steps: no moving obstacle left behind a wall, centres inside {min(inside_counts):.2f} to "
          f"{max(inside_counts):.2f} of 8 on average")


def test_rejects_bad_settings():
    bad = (dict(distance_mode="coords"), dict(distance_mode="camera"), dict(obstacle_speed_min=1.5),
           dict(static_obstacles=0), dict(obstacle_layout="square"), dict(arena_width=2.0), dict(max_xy_vel=6.0))
    for kw in bad:
        mode = kw.pop("distance_mode", "ground_truth")
        cfg = DQNConfig(**{**PLAIN, **ARENA, "camera_count": 1 if mode == "ground_truth" else 2, **kw})
        try:
            E.DroneNav2DEnv(num_envs=1, cfg=cfg, device="cpu", num_obstacles=8, distance_mode=mode)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw} in mode {mode}")
    print("  rejects coords and camera modes, a speed floor above the cap, no static obstacle, an unknown layout, "
          "a narrow arena, a speed that could jump a wall")


def test_no_distance_limit_in_arena():
    for cls, extra in ((E.DroneNav2DEnv, PLAIN), (E.InertialDroneNav2DEnv, {})):
        cfg = DQNConfig(**{**extra, **ARENA, "arena_width": 100.0})
        env = cls(num_envs=1, cfg=cfg, device="cpu", num_obstacles=0)
        env.reset()
        env.pos[:] = torch.tensor([-45.0, -4.5])
        env.target[:] = torch.tensor([45.0, 4.5])
        _, _, terminated, truncated, _ = env.step(torch.zeros(1, 3))
        assert not (terminated | truncated).any(), cls.__name__
    print("  a drone 90 m from its target inside a wide arena is not out of bounds")


if __name__ == "__main__":
    for test in (test_reset_layers, test_walls_seen_and_hit_with_no_obstacles, test_walls_hide_what_is_behind_them,
                 test_all_around_view, test_replacement, test_obstacles_stay_inside_all_episode, test_rejects_bad_settings,
                 test_no_distance_limit_in_arena):
        print(test.__name__)
        test()
    print("all tests passed")
