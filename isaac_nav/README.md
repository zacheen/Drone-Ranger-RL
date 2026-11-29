# isaac_nav — 3D (Isaac Lab) training, rewritten from scratch

The same task as the 2D env (`dqn_2d_standalone_oscillation`), flown by the Isaac Lab multirotor at a fixed height.
It reuses the 2D code for the parts that must stay identical: obstacle layouts, the state vector, the reward and
the episode outcomes. Isaac only replaces the motion (physics plus a cascaded velocity controller) and the
distance readings (one forward OAK-D-Lite-like depth camera, 73° HFOV, binned into the same sectors as 2D).

| file | role |
|---|---|
| `isaac_config.py` | Isaac's own default for every `DQNConfig` field, used by every entry point |
| `nav_env.py` | Isaac `DirectRLEnv` and a wrapper with the 2D env's interface |
| `depth_bins.py` | depth image → per-sector minimum distance (pure torch) |
| `dqn_trainer.py` | the DQN loop (same algorithm as `train_dqn.py`) |
| `train_isaac.py` | training entry point (resume from a 2D checkpoint to fine-tune) |
| `eval_isaac.py` / `eval_core.py` | greedy evaluation; outcome rates, crash kinds, gap groups, camera-vs-geometry reading error |
| `step_response.py` / `response_fit.py` | Phase 0: measure the drone's lag, acceleration and delay |
| `render_backend.py` | renders with D3D12 on Windows, see below |

The settings must match the 2D policy: `--camera_count 1 --sensor_min_range 0.4 --obs_velocity 1`.
Isaac's defaults hold baseline v8.1's `--proximity_clearance true --action_history 3` since `isaac_v8.1`, so a checkpoint trained before it needs `--proximity_clearance sensor --action_history 0`.
`--sensor geometry` feeds the policy exact 2D readings at the Isaac pose; the gap between the camera run and
the geometry run is what the camera costs, and the gap between geometry and 2D is what the dynamics cost.

The entry points take their defaults from `isaac_config.py`, not from the 2D defaults in `dqn_config.py`, so a 2D baseline change reaches Isaac only when that file changes.
It splits the fields into the task, meaning the state, sensors and reward, and training, meaning the learning rate, replay and decay.
A task value follows 2D once an Isaac experiment confirms it, and a training value is tuned for Isaac alone.
Importing the file fails when a `DQNConfig` field is not listed there, and `python isaac_nav/test_isaac_config.py` checks it without Isaac Sim.

On Windows every entry point renders with D3D12, because Vulkan returned all-zero depth images on alternate frames once the tiled camera image grew past about 800x600, which 256 envs at 80x60 already exceeds.
Pass `--kit_args="--/app/vulkan=true"` to keep Vulkan, and Linux always keeps it. The `=` matters, since argparse reads a separate value that starts with `--` as another option.
Whatever the backend, `nav_env.py` renders again when an env's depth image is entirely zero and raises if two more renders leave it blank, so a missing frame never reaches the policy as free space.
The training and evaluation logs end with how many camera reads needed that. `python isaac_nav/test_depth_guard.py` and `python isaac_nav/test_render_backend.py` test both parts without Isaac Sim.
[VULKAN_BLANK_DEPTH.md](VULKAN_BLANK_DEPTH.md) says how to detect the fault on a machine, what is known about its cause, which settings were already ruled out and what it means for earlier results.

## Run order

```bash
# 0. step response: are tau / accel / delay inside the 2D training ranges?
python isaac_nav/step_response.py --headless

# 1. zero-shot evaluation of the 2D policy, camera and geometry
#    defaults are the Isaac evaluation protocol, seed 777, 64 envs x 21 rounds = 1344 episodes
CK=dqn_2d_standalone_oscillation/runs/C2_cam1_min04/s8/checkpoints/s8_final.pt
COMMON="--camera_count 1 --sensor_min_range 0.4 --obs_velocity 1 --proximity_clearance sensor --action_history 0 --headless"
python isaac_nav/eval_isaac.py --checkpoint $CK --sensor camera   $COMMON
python isaac_nav/eval_isaac.py --checkpoint $CK --sensor geometry $COMMON

# 2. fine-tune in Isaac from the 2D policy
python isaac_nav/train_isaac.py --resume_from $CK --output_dir runs_isaac/ft1 --num_envs 64 $COMMON
```

Run python with `-u` whenever an entry point's output goes to a file or a pipe, and through `conda run` also pass `--no-capture-output`.
- Without `-u` the `print` lines never reach the file, most likely because Kit ends the process at shutdown before Python flushes its buffered stdout. The run still exits 0 and its log holds Kit's own startup lines, so it looks finished.
- Observed on 2026-11-27. Three `eval_isaac.py` runs on the laptop logged no results, and a probe of 8 launches on Explorer inside the Isaac Sim container logged none of its result lines. Run the same way on the laptop, the probe's plain `print` lines were lost and the same lines with `flush=True` all arrived.
- `train_isaac.py` is safe either way, since it prints every line with `flush=True` and writes `train.log` itself. A local run without `-u` kept all 300 of its episode lines in its stdout copy.
- `eval_isaac.py`, `step_response.py`, `play_isaac.py` and `camera_debug.py` are safe either way since 2026-11-28, because they print their output with `flush=True`.
- Before reading an evaluation log, check that it holds the `episodes` line. A log without it lost its output, which says nothing about how the run went.
