# Blank depth images from the Isaac camera under Vulkan on Windows

This file is written for an agent working on `isaac_nav/`.
It says how to tell whether a machine has the bug, what is known about the cause, and how the code in this repo handles it.
The measurements were made between 2026-11-26 and 2026-11-28 and concern closed-source software outside this repo, so check them again after a driver or Isaac Sim upgrade.

## Short version

- Symptom. On some env steps the `TiledCamera` annotator `distance_to_camera` returns a depth image that is exactly 0.0 in every pixel, for every env at once.
- Effect. `depth_bins.depth_to_bins` treats a range of 0 as no hit, so every sector reads the 10 m far clip and the policy sees open space. A policy evaluated on such frames flies into obstacles. In training the proximity penalty reads the sensor clearance, so the reward is wrong on those steps too. Crash detection uses the geometry and the contact sensor and is not affected.
- Trigger. The Vulkan backend on one Windows laptop, once the tiled camera image is larger than about 800x600. D3D12 on the same machine never showed it.
- Fix, in two layers since `isaac_v8.0.1` (`ee0d719` on `dev_isaac`).
  - Layer 1 prevents the fault. Every `isaac_nav` entry point renders with D3D12 on Windows. A run trained under D3D12 scored the same as one trained under Vulkan, see "Training under D3D12 gives the same result as under Vulkan" below.
  - Layer 2 is the second safeguard. `NavEnv` re-renders any all-zero image up to twice and raises if it stays blank, so a blank frame that gets past layer 1 still never reaches the policy.
- Not seen on Explorer. Its T4 node under Linux and Vulkan was clean in 6 of 6 launches at 1280x960 and 2 of 2 at 640x480, see "Where it was not seen" below.
- Unknown. Whether Kaggle has it. It can only use Vulkan too, and the guard's count in its logs is what answers it.

## Where it was seen

| Item | Value |
|---|---|
| OS | Windows 11 Pro |
| GPUs | NVIDIA GeForce RTX 5060 Laptop GPU with 8 GB, plus an AMD Radeon iGPU, hybrid graphics |
| NVIDIA driver | 581.91, Windows driver version 32.0.15.8191 dated 2025-11-15 |
| Vulkan loader | 1.4.321.1, installed with the GPU drivers |
| Isaac Sim | 5.1.0, pip install |
| Isaac Lab | from source at `37ddf62` |
| Extensions | `omni.replicator.core` 1.12.27 and `omni.syntheticdata` 0.6.13 |
| Experience file | `isaaclab.python.headless.rendering.kit`, which sets `app.vulkan = true` |
| Camera | one `TiledCamera` per env, 80x60, `data_types=["distance_to_camera"]`, `depth_clipping_behavior="none"`, clipping range 0.05 to 10 m |

## Where it was not seen

Explorer ran the probe below on `isaac_v8.0.1` code on 2026-11-27, as Slurm job 12210242.

| Item | Value |
|---|---|
| Node | d1025, Linux, Apptainer image `isaac-sim_5.1.0.sif` with Isaac Lab v2.3.2 |
| GPU | Tesla T4 with 15 GB, driver 570.86.15 |
| Backend | Vulkan, the only one on Linux |

- Six launches at 256 envs, 1280x960 tiled, were all clean, with `[GUARD] 0` and no blank env on any of the 40 steps. On the affected laptop the same probe under Vulkan was blank in 4 of 6 launches of its final interleaved batch.
- Two launches at 64 envs, 640x480, were clean too.
- The six 256-env launches gave the same per-step p90 to the millimetre. The 64-env p90 over the first 10 steps matched a D3D12 run of the probe on the laptop to the millimetre, so the depth itself agrees across the two machines.
- Six clean launches make a rate as high as the laptop's unlikely, but they cannot rule out a rare fault. The guard's count in Explorer logs keeps checking it.

## What a blank frame looks like

- Every pixel of the image is exactly 0.0. A real range is never 0, because no-hit pixels are `inf` under `depth_clipping_behavior="none"` and the near clip is 0.05 m.
  - An image that is entirely `inf` is a valid frame of open space.
  - An image with only some zero pixels is not this bug.
- All envs go blank on the same step, since they share one tiled render product.
- In a bad launch the annotator's raw buffer alternates between two device pointers from step to step. One of them always holds a valid image and the other is never written. The buffer size it reports is the whole tiled product, for example 4,915,200 bytes for 1280x960 float32.
- Whether a launch is bad is decided when it starts. A launch clean at its first steps stayed clean through every 40-step probe, and under default settings a bad launch repeats the same per-step pattern for the same actions.
  - With the probe below at 256 envs, layout seed 777 and the action generator seeded 0, every bad launch under default settings had all 256 envs blank at steps 1, 3 and 5 and at every step from 25 to 39, which is 18 of 40 steps, and no blank env at the other steps.
- The first read after a reset can already be blank.

## When it triggers

`TiledCamera._tiling_grid_shape` lays the envs out with `cols = ceil(sqrt(N))` and `rows = ceil(N / cols)`, so the render product is `cols * width` by `rows * height`.
The image size decides whether the bug appears, not the env count.

| Envs at 80x60 | Grid | Tiled image | Vulkan result on the affected laptop |
|---|---|---|---|
| 64 | 8 x 8 | 640x480 | never blank in about 14 launches |
| 100 | 10 x 10 | 800x600 | not run with 100 envs, though 800x600 was clean when reached with larger tiles |
| 128 | 12 x 11 | 960x660 | blank in 2 of 2 launches |
| 256 | 16 x 16 | 1280x960 | blank in most launches, see the rates below |

The threshold was located at 64 envs with larger tiles, 3 launches each.

| Tile | Tiled image | Float32 bytes | Result |
|---|---|---|---|
| 90x68 | 720x544 | 1,566,720 | clean in 3 of 3 |
| 100x75 | 800x600 | 1,920,000 | clean in 3 of 3 |
| 104x78 | 832x624 | 2,076,672 | blank in 3 of 3 |
| 110x83 | 880x664 | 2,337,280 | blank in 3 of 3 |
| 160x120 | 1280x960 | 4,915,200 | blank in 3 of 3 |

The rate at 1280x960 drifted within one day on the same machine.
It was 4 of 21 launches in the first session, then 15 of 17 a few hours later, and 4 of 6 in the final interleaved batch.

`eval_isaac.py` defaulted to `--num_envs 256` until 2026-11-28, so an evaluation run without that flag on older code is already above the threshold. It now defaults to 64 envs, 640x480.

## How to detect it

### On code at isaac_v8.0.1 or later

1. Check which backend ran.
   - Every entry point prints `[render_backend] D3D12, kit_args='...'` or `[render_backend] Vulkan, kit_args='...'` once its arguments are parsed.
   - `train_isaac.py` also writes `render_backend=...` into the header of `train.log`.
   - Kit's startup table in stdout carries `Graphics API: D3D12` or `Graphics API: Vulkan`, which is what the renderer really used.
2. Read the guard's count.
   - `train_isaac.py` ends with `[ISAAC DQN] camera reads re-rendered for an all-zero depth image: N` and `eval_isaac.py` with `[EVAL_ISAAC] camera reads re-rendered for an all-zero depth image: N`. Both print it in a `finally` block, so it is there even when the run ends in an exception.
   - `eval_isaac.py` flushes its result lines and this count since 2026-11-28, so they reach a log file without `-u`. On older code they reach it only with `-u`. `train_isaac.py` prints every line with `flush=True` and also writes it into `train.log`, so it needs no `-u`.
   - While running, `NavEnv` prints `[NavEnv] all-zero depth image re-rendered on N reads so far` at the 1st, 10th and 100th re-rendered read and at every 1000th after that.
   - The count belongs to one process. A stage split across processes with `--resume_state`, such as a Kaggle chain cut at its session limit, appends one count per process to the same `train.log`, so its total is their sum.
3. Interpret the count.
   - N equal to 0 means no blank frame reached the guard in that run.
   - N above 0 means the platform has the fault at that image size and the guard recovered every case. The run's results still hold. Report the count anyway, since it is the only evidence about that platform.
   - `RuntimeError` with the text `envs still have an all-zero depth image after 2 re-renders` means a frame could not be recovered and the run stopped. Nothing blank reached the policy or the replay buffer.
4. To provoke the fault on purpose, run above 800x600 with Vulkan. On Windows that needs `--kit_args=--/app/vulkan=true`, for example `eval_isaac.py --checkpoint <ckpt> --num_envs 256 --kit_args=--/app/vulkan=true`. On Linux the default is already Vulkan.

### On code before isaac_v8.0.1

That code has no guard and no backend switch, so every Windows run used Vulkan.

1. `eval_core.py` prints `camera vs geometry readings |diff|: median ... m, p90 ... m, p99 ... m` for a camera evaluation. Judge by the p90.
   - Healthy evaluations had p90 between 0.031 and 0.037 m.
   - The evaluation of the isaac_v1 s8 final checkpoint at 256 envs under Vulkan without the guard had p90 7.827 m.
   - p99 was 8.66 to 8.80 m in healthy and broken evaluations alike, so it does not separate them.
2. The success rate drops and the extra failures are contact crashes. The same isaac_v1 checkpoint scored 98.14% at 64 envs and 73.14% at 256 envs, every failure a physical-contact crash.
3. Training logs carry no signal, because training sets `geometry_readings=False` and never compares the camera with the geometry. A training run is at risk only when its tiled image was above 800x600 on an affected machine. The Isaac training runs checked when this was written, isaac_v1 and the Kaggle chains, used 64 envs at 80x60, which is 640x480.

### A probe that needs no checkpoint

This is the diagnostic used during the hunt, with the backend call and the guard count added.
Save it outside the repo, set `REPO` to the repo root, and run it with the Isaac Lab Python and `OMNI_KIT_ACCEPT_EULA=YES`.
Its prints flush and its commands pass `-u`. Without either, a probe whose output goes to a file prints nothing at all, as the README's run order explains.

```python
import argparse
import os
import sys

REPO = os.environ["REPO"]
sys.path.insert(0, os.path.join(REPO, "dqn_2d_standalone_oscillation"))
sys.path.insert(0, os.path.join(REPO, "isaac_nav"))
from isaac_config import add_config_args, config_from_args
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=40)
add_config_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
cfg = config_from_args(args)
try:
    from render_backend import prefer_d3d12_on_windows
    prefer_d3d12_on_windows(args)
except ImportError:
    print("[BACKEND] code before isaac_v8.0.1, Kit default", flush=True)
app = AppLauncher(args).app

import torch
import nav_env
from dqn_action_space import discrete_action_to_continuous

env = nav_env.make_env(cfg, args.num_envs, 8, sensor="camera", seed=777)
inner = env.env
cam = inner._camera
g = torch.Generator().manual_seed(0)
try:
    env.reset()
    zeros, p90 = [], []
    for _ in range(args.steps):
        a = torch.randint(0, cfg.num_actions, (env.num_envs,), generator=g).to(env.device)
        env.step(discrete_action_to_continuous(a, env.device, cfg))
        d = cam.data.output["distance_to_camera"]
        zeros.append(int((d.flatten(1).abs().amax(dim=1) == 0).sum()))
        diff = (inner.last_camera_readings - inner.last_geometry_readings).abs().flatten()
        p90.append(round(float(diff.quantile(0.9)), 3))
    print("[ZEROS]", zeros, flush=True)
    print("[P90]", p90, flush=True)
    print("[GUARD]", getattr(inner, "blank_depth_steps", "no guard in this code"), flush=True)
finally:
    env.close()
    app.close()
```

```bash
REPO=/path/to/repo OMNI_KIT_ACCEPT_EULA=YES python -u probe_blank_depth.py --headless --num_envs 256
REPO=/path/to/repo OMNI_KIT_ACCEPT_EULA=YES python -u probe_blank_depth.py --headless --num_envs 256 --kit_args=--/app/vulkan=true
```

How to read the output
- `[ZEROS]` is the number of blank envs at each step. It shows blanks only on code without the guard, since the guard has already replaced them by the time the probe reads the buffer.
- `[P90]` is the camera against the geometry at each step, about 0.05 m on a healthy step and about 9 m on a blank one.
- `[GUARD]` is the number of reads the guard re-rendered, on code that has the guard.

Run each condition in at least 5 separate launches and interleave the conditions, because the fault is decided per launch.
The pre-guard form of this script ran on `13ba972`. This form, with plain `print` lines and `python -u`, ran in 8 launches on Explorer on `isaac_v8.0.1` code on 2026-11-27.

## What is known about the cause

### Established

- It depends on the graphics backend. In one interleaved batch Vulkan was blank in 4 of 6 launches and D3D12 in 0 of 6. D3D12 was also clean in 3 earlier launches, 9 of 9 in all.
- D3D12 gives the same depth. It matched Vulkan within 0.1 mm at the same poses, a second D3D12 launch reproduced the first bitwise, and the median step time at 256 envs was 130 to 145 ms under either backend.
- It is not a read race on the CUDA side. A blank buffer re-read after `torch.cuda.synchronize()`, after `wp.synchronize()` and after waits of 20 ms, 100 ms, 500 ms and 2 s stayed blank, and a valid buffer stayed valid.
- It is not specific to the CUDA copy. Replacing Isaac Lab's annotator with a `device="cpu"` one, which reads back through the host, was blank in 4 of 4 launches at 256 envs and clean in 2 of 2 at 64 envs.
- It is not specific to one annotator. With extra `rgb` and `distance_to_image_plane` annotators on the same render product, those went blank on alternate steps while Isaac Lab's own `distance_to_camera` stayed valid. The device pointers rotate across annotators, and whether a buffer is blank follows the annotator and the step, not the pointer.
- It is not this repo's code. An apparent bisect to commit `6f7180d` was wrong. It came from the per-launch intermittency, and that commit later ran clean.
- Re-reading without rendering does not help. `camera.update(0.0, force_recompute=True)` alone still returns the blank image. `sim.render()` followed by that update returns a valid image of the current pose.

### Not established

- Which closed-source component fails, the RTX renderer and `omni.syntheticdata` inside Kit, or the NVIDIA Vulkan driver.
  - A reading of the `omni.syntheticdata` graph pointed at the GPU node `SdPostRenderVarTextureToBuffer`. The host path goes through `SdPostRenderVarToHost` instead, and it failed too, which suggests the fault lies upstream of both nodes, in the render var itself or in how Vulkan hands it over. That is an inference, not a measurement.
- Whether the boundary is an allocation size. The threshold lies between 1,920,000 and 2,076,672 bytes of float32 depth, just under 2 MiB, which is 2,097,152 bytes. Row padding could push the larger size over 2 MiB, but nobody checked.
- Whether a newer NVIDIA driver fixes it. Not tried.

## Settings that did not fix it

Every row ran at 256 envs, 1280x960, under Vulkan, and counts the launches with any blank frame.
A clean launch can happen by chance, so a row with one or two clean launches is not evidence of a fix.

| Setting passed through `--kit_args=` | Blank launches |
|---|---|
| `--/exts/omni.kit.renderer.core/present/enabled=false` | 2 of 3 |
| `--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/rtx/realtime/mgpu/enabled=false` | 2 of 3 |
| `--/rendergraph/maxFramesInFlight=1` | 2 of 3, still two alternating pointers |
| `--/exts/omni.syntheticdata/renderVarTextureToBuffer/cudaCopyNoStride=false` | 3 of 3 |
| `--/exts/omni.kit.renderer.core/parallelStartup/enabled=false` | 2 of 3 |
| `--/rtx/post/aa/op=0` | 2 of 2 |
| `--/rtx/post/aa/op=1` | 1 of 2 |
| `--/rtx/post/aa/op=2` | 1 of 2 |
| `--/rtx/post/dlss/execMode=2` | 2 of 2 |
| `--/rtx/post/aa/op=3`, the default, as the control of the four rows above | 2 of 2 |
| `--/rendergraph/intraFrameReuse=false` | 1 of 2 |
| `--/rtx/resourcemanager/deferedCudaInteropResourceMemoryFree=true` | 1 of 2 |
| `--/rtx/resourcemanager/gpuMemoryChunkSize=268435456` | 1 of 2 |
| `--/app/vulkan=true`, the control of the three rows above | 1 of 2 |

- The experience file already sets `asyncRendering` to false and `waitIdle` to true, so there is no switch to synchronous rendering left to try.
- Line 66 of that file reads `exts."omni.renderer.core".present.enabled=false`, which misses `.kit.` in the extension name, so the present thread it means to disable stays on. Disabling it under the correct key, the first row, did not help, so the typo is not the cause.

### One lead left open

`--/rtx/resourcemanager/maxPercentageToSliceChunk=0.0` was clean in 2 of 2 launches while its control was blank in 1 of 2.
Two launches cannot separate that from chance, and it was not followed up because D3D12 was clean.
Anyone who must stay on Vulkan on an affected Windows machine should test it first, over at least 6 launches interleaved with a control.

## The fix in this repo

The fix has two layers. Layer 1 removes the cause on Windows, and layer 2 is the second safeguard for any blank frame that still gets through. Keep both, since neither covers what the other does.

### Layer 1, D3D12 on Windows

`isaac_nav/render_backend.py` holds `prefer_d3d12_on_windows(args)`.
`train_isaac.py`, `eval_isaac.py`, `play_isaac.py`, `camera_debug.py` and `step_response.py` call it right after `parse_args()` and before `AppLauncher(args)`.

- On Windows, when `args.kit_args` does not already set `/app/vulkan`, it appends `--/app/vulkan=false`, which makes Kit render with D3D12.
- On Linux it changes nothing, since Linux has no D3D12.
- It prints the backend and returns its name, and `train_isaac.py` logs that name in its header.
- `--kit_args=--/app/vulkan=true` forces Vulkan on Windows. The `=` matters, because argparse reads a separate value starting with `--` as another option and rejects `--kit_args "--/app/vulkan=true"`.
- The experience file's comment says Vulkan was enabled to avoid a torch and CUDA 12 error on Windows. A full 3000-episode training run under D3D12 on the affected laptop hit no such error, see "Training under D3D12 gives the same result as under Vulkan" below. If it ever appears, the override above is the way back.
- `isaac_nav/test_render_backend.py` tests it.

#### Training under D3D12 gives the same result as under Vulkan

The arm `ISAAC_BASE_NOCUR`, one 8-obstacle stage of 3000 episodes at 64 envs, was trained twice with seed 1.
- `ISAAC_BASE_NOCUR_r2` on the affected laptop on `isaac_v8.0.1` under D3D12, which logged `render_backend=D3D12` and a guard count of 0.
- `ISAAC_BASE_NOCUR_r1` under Vulkan on code before `isaac_v8.0.1`, to episode 2500 on Kaggle and the rest on Explorer resumed from the full state.

Both were evaluated on 2026-11-28 on the laptop under D3D12, on seed 777 with 1344 episodes per checkpoint.

| Training | ep2800 | ep2900 | final | Mean of the three | Crash, mean |
|---|---|---|---|---|---|
| r2, laptop, D3D12 | 96.73% | 96.73% | 97.92% | 97.13% | 2.87% |
| r1, Kaggle then Explorer, Vulkan | 96.80% | 96.13% | 98.29% | 97.07% | 2.83% |

- The gap is evaluation noise. At 1024 episodes per checkpoint the order was reversed, 96.94% against 97.17%.
- The guard re-rendered nothing in any of the six evaluations, and the laptop run's camera vs geometry p90 was 0.030 to 0.034 m.
- The Vulkan run had 4 timeouts in 4032 episodes and the D3D12 run none. Every other failure was a crash.
- This is one run of each, so it rules out a large platform difference but not a small one.

### Layer 2, the re-render guard as the second safeguard

#### Purpose

Layer 1 keeps blank frames from happening. The guard is the second safeguard for every case layer 1 does not cover, and it is not expected to fire in normal use.

- It is the only protection on Linux hosts such as Kaggle and Explorer, which have only Vulkan.
- It protects a Windows run that forces Vulkan with `--kit_args=--/app/vulkan=true`.
- It catches an all-zero image from any other cause on either backend, such as a later driver or Isaac Sim version.
- Without it a blank frame passes silently, since `depth_to_bins` reads it as open space at the far clip and nothing in the run reports it.

Layer 1 is still needed with the guard in place. Under Vulkan on the affected laptop a bad launch was blank on 18 of the probe's 40 steps, and every blank step costs a re-render of about 30 ms at 256 envs.

Under D3D12 the guard re-rendered nothing in a full 3000-episode training run on the affected laptop or in the evaluations of its checkpoints. A count above 0 under D3D12 is therefore a new finding and should be reported together with the log.

Forcing Vulkan showed that it works. The isaac_v1 s8 final checkpoint at 256 envs scored 73.14% under Vulkan without the guard and 97.27% with it, the guard recovering 3089 reads, against 97.46% under D3D12. The table under "Effect on one evaluation" below has the details.

#### How it works

- `depth_bins.read_depth_skipping_blank(read, rerender, max_rerenders)` reads a batch and looks for envs whose image is entirely 0. If it finds any, it re-renders and reads again, up to `max_rerenders` times, and raises `RuntimeError` if an env is still blank. It returns the depth and the number of re-renders.
- `NavEnv._camera_readings` calls it with `NavEnv._depth_image` and `NavEnv._rerender_camera`, and `NavEnvCfg.camera_max_rerenders` is 2.
- `_rerender_camera` calls `self.sim.render()` and then `self._camera.update(0.0, force_recompute=True)`. The update is needed because `TiledCamera` copies the annotator only for envs marked outdated, and the step's scene update has already cleared those marks. The dt of 0 keeps the sensor's clock where it was.
- `NavEnv.blank_depth_steps` counts the reads that needed a re-render, including one that ended in the exception, and `NavEnvWrapper.blank_depth_steps` exposes it.
- A recovered image shows the current pose, not an old frame. Against the exact geometry it matched with p90 0.05 m, the same as a normal step, while the previous frame against the current geometry differed by 0.2 m. Simulation time and pose did not change.
- A re-render cost about 30 ms at 256 envs, against about 2 ms for the update alone. A step without a blank image costs one extra reduction over the depth batch, which was not timed on its own.
- The guard never fills a blank image with the previous frame, the geometry or the far clip, since each of those would feed wrong readings to the policy and the replay buffer without leaving a trace.
- When nothing is blank the guard touches no random number generator and changes no reading.
- `isaac_nav/test_depth_guard.py` tests it and needs no Isaac Sim.

### Effect on one evaluation

The isaac_v1 s8 final checkpoint on seed 777, 1024 episodes in each row.

| Envs | Backend | Guard | Success | Camera vs geometry p90 | Re-rendered reads |
|---|---|---|---|---|---|
| 64 | Vulkan | no | 98.14% | 0.032 m | not counted |
| 256 | Vulkan | no | 73.14% | 7.827 m | not counted |
| 256 | Vulkan | yes | 97.27% | 0.037 m | 3089 |
| 256 | D3D12 | no | 97.46% | 0.036 m | not counted |

The fix corrects the measurement and does not make a policy better.
The gap of about 0.7 to 0.9 points between the 256-env rows and the 64-env row is not explained. The two env counts may draw different layouts, which was not checked.

## Porting the fix elsewhere

For another branch or project that renders an Isaac Lab `TiledCamera`
1. Call a backend selector like `prefer_d3d12_on_windows` after argument parsing and before `AppLauncher` is built, in every script that launches the app, and log which backend ran.
2. Put the blank check between the annotator read and any use of the depth. Recover with `sim.render()` followed by `camera.update(0.0, force_recompute=True)`, and raise when recovery fails rather than substituting a value.
3. Print the re-render count at the end of every training and evaluation run, in the `finally` path.
4. Copy `test_depth_guard.py` and `test_render_backend.py` and run them.

## Verifying a machine

1. Run the unit tests in the plain training env with `python isaac_nav/test_depth_guard.py` and `python isaac_nav/test_render_backend.py`.
2. Run the probe or `eval_isaac.py` at 256 envs with the default backend over several launches. A healthy machine gives `[GUARD] 0`.
3. On Windows, repeat with `--kit_args=--/app/vulkan=true` to learn whether that machine has the Vulkan fault. A nonzero count with an evaluation result close to the D3D12 one means the guard is doing its job.
4. On Linux only Vulkan exists. Run the probe at 256 envs over at least 5 launches and report the count. Explorer passed this check, as "Where it was not seen" says.

## What this means for earlier results

- Every Isaac camera run on Windows before isaac_v8.0.1 used Vulkan. It is suspect only when its tiled image was above 800x600, and an evaluation of that kind can be checked by its camera vs geometry p90.
- The isaac_v1 evaluations at 64 envs, 98.34, 98.63 and 98.14% for ep1300, ep1400 and final, had p90 near 0.03 m and are unaffected.
- Runs on Linux before isaac_v8.0.1 have no guard and no count. Their evaluations can be checked by p90 in the same way, and their training cannot be checked from the logs.

## Lessons from the hunt

- The fault is decided per launch. Compare conditions over several interleaved launches each and report k of n. A single clean launch proves nothing, which is how the false bisect to `6f7180d` happened.
- The rate drifts, from 4 of 21 launches to 15 of 17 within a few hours on the same machine, so a rate measured in one session does not carry over to the next.
- Judge whether a configuration is exposed by the size of its tiled image, not by its env count.
