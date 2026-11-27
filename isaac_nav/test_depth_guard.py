"""Tests for read_depth_skipping_blank. They need no Isaac Sim, so they run in the plain training env.

    python isaac_nav/test_depth_guard.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from depth_bins import read_depth_skipping_blank  # noqa: E402


class FakeCamera:
    """Hands out a queue of depth batches. Each rerender() moves to the next one, and the last one repeats."""

    def __init__(self, *batches):
        self.batches = list(batches)
        self.rerenders = 0

    def read(self):
        return self.batches[min(self.rerenders, len(self.batches) - 1)]

    def rerender(self):
        self.rerenders += 1


def _valid(n=3, h=4, w=5):
    return torch.full((n, h, w), 2.5)


def test_valid_batch_is_not_rerendered():
    cam = FakeCamera(_valid())
    depth, renders = read_depth_skipping_blank(cam.read, cam.rerender, 2)
    assert renders == 0 and cam.rerenders == 0
    assert torch.equal(depth, _valid())


def test_no_hit_and_partly_zero_images_are_not_blank():
    d = _valid()
    d[0] = math.inf
    d[1, 0, 0] = 0.0
    cam = FakeCamera(d)
    _, renders = read_depth_skipping_blank(cam.read, cam.rerender, 2)
    assert renders == 0


def test_one_blank_env_is_rerendered_until_valid():
    blank = _valid()
    blank[2] = 0.0
    cam = FakeCamera(blank, _valid())
    depth, renders = read_depth_skipping_blank(cam.read, cam.rerender, 2)
    assert renders == 1 and cam.rerenders == 1
    assert torch.equal(depth, _valid())


def test_channel_dim_is_accepted():
    blank = _valid()[..., None].clone()
    blank[0] = 0.0
    cam = FakeCamera(blank, _valid()[..., None])
    _, renders = read_depth_skipping_blank(cam.read, cam.rerender, 2)
    assert renders == 1


def test_persistent_blank_raises_after_the_limit():
    blank = _valid()
    blank[:] = 0.0
    cam = FakeCamera(blank)
    try:
        read_depth_skipping_blank(cam.read, cam.rerender, 2)
    except RuntimeError as e:
        assert "3 of 3 envs" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
    assert cam.rerenders == 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
