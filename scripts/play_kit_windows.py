# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Kit playback with Isaac Sim's OpenUSD bindings on Windows."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path


def configure_kit_usd():
    """Choose Kit's USD before Isaac Lab imports native USD modules."""
    isaacsim = find_spec("isaacsim")
    if isaacsim is None or isaacsim.origin is None:
        raise SystemExit("Isaac Sim is missing from the active Python environment.")
    cache = Path(isaacsim.origin).parent / "extscache"
    extensions = [path for path in cache.glob("omni.usd.libs-*") if (path / "bin" / "usd_tf.dll").is_file()]
    if len(extensions) != 1:
        raise SystemExit(f"Expected one Windows omni.usd.libs extension in {cache}, found {len(extensions)}.")
    extension = extensions[0]
    bin_path = str(extension / "bin")

    import pxr

    # The pip package supplies the pxr namespace. Put Kit's native bindings first
    # and remove the incompatible USD Exchange DLL directory for this process.
    pxr.__path__.insert(0, str(extension / "pxr"))
    for name in ("PATH", "PXR_USD_WINDOWS_DLL_PATH"):
        entries = os.environ.get(name, "").split(os.pathsep)
        entries = [entry for entry in entries if entry and Path(entry).name.casefold() != "usd_exchange.libs"]
        os.environ[name] = os.pathsep.join([bin_path, *entries])
    return os.add_dll_directory(bin_path)


if __name__ == "__main__":
    # Keep the DLL directory registered until playback and Kit shutdown finish.
    kit_dll_directory = configure_kit_usd() if sys.platform == "win32" else None
    from isaaclab.cli import play

    play(["--visualizer", "kit", *sys.argv[1:]])
