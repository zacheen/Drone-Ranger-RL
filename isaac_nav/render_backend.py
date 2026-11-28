"""Graphics backend for the Isaac Sim apps that the isaac_nav scripts launch."""
import sys

VULKAN_FLAG = "--/app/vulkan"


def _vulkan_value(kit_args):
    """The value the last --/app/vulkan=... token in kit_args sets, or None. AppLauncher splits kit_args on
    whitespace, so tokens are compared by their key, not searched as substrings."""
    value = None
    for token in kit_args.split():
        key, _, val = token.partition("=")
        if key == VULKAN_FLAG:
            value = val
    return value


def prefer_d3d12_on_windows(args):
    """Add --/app/vulkan=false to args.kit_args on Windows unless kit_args already sets /app/vulkan.
    Returns the backend name for the log.

    Isaac Lab's camera experience turns Vulkan on. On a Windows laptop with an RTX 5060 and an AMD iGPU
    under Isaac Sim 5.1, Vulkan launches whose tiled camera image exceeded about 800x600 mostly returned
    all-zero render vars on alternate frames, while D3D12 launches never did. D3D12 depth matched Vulkan's
    to within 0.1 mm at the same poses. Linux has no D3D12 and keeps Vulkan.
    To force Vulkan on Windows pass --kit_args=--/app/vulkan=true, since argparse rejects the form with a
    space between the flag and its value."""
    if sys.platform == "win32" and _vulkan_value(args.kit_args) is None:
        args.kit_args = f"{args.kit_args} {VULKAN_FLAG}=false".strip()
    backend = "D3D12" if _vulkan_value(args.kit_args) in ("false", "0") else "Vulkan"
    print(f"[render_backend] {backend}, kit_args={args.kit_args!r}", flush=True)
    return backend
