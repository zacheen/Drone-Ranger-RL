"""Tests for prefer_d3d12_on_windows. They need no Isaac Sim, so they run in the plain training env.

    python isaac_nav/test_render_backend.py
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import render_backend as rb  # noqa: E402


def _run(kit_args, platform):
    args = argparse.Namespace(kit_args=kit_args)
    saved = rb.sys.platform
    rb.sys.platform = platform
    try:
        backend = rb.prefer_d3d12_on_windows(args)
    finally:
        rb.sys.platform = saved
    return backend, args.kit_args


def test_windows_default_becomes_d3d12():
    assert _run("", "win32") == ("D3D12", "--/app/vulkan=false")


def test_windows_keeps_other_args():
    assert _run("--ext-folder=C:/x", "win32") == ("D3D12", "--ext-folder=C:/x --/app/vulkan=false")


def test_windows_explicit_vulkan_is_honoured():
    assert _run("--/app/vulkan=true", "win32") == ("Vulkan", "--/app/vulkan=true")


def test_lookalike_path_is_not_an_override():
    assert _run("--ext-folder=C:/app/vulkan-tools", "win32")[0] == "D3D12"


def test_linux_is_unchanged():
    assert _run("", "linux") == ("Vulkan", "")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
