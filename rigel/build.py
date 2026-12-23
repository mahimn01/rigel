"""Builds rigel's native core.

What it does: compiles core.mm with Apple's clang++ into _core.dylib, next to it (about two seconds).
When: automatically on first use, and again whenever core.mm is newer than the built file.
How to run by hand: python -m rigel.build
What it changes: only rigel/_core.dylib.
"""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "core.mm"
CORE = HERE / "_core.dylib"


def build(force: bool = False) -> Path:
    if platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise RuntimeError("rigel needs a Mac with an Apple chip (M1 or newer) and macOS 15 or newer")
    if force or not CORE.exists() or CORE.stat().st_mtime < SOURCE.stat().st_mtime:
        # Built under a private name first, so a program that starts meanwhile never loads half a file
        part = CORE.with_suffix(f".{os.getpid()}.part")
        command = ["/usr/bin/xcrun", "clang++", "-O3", "-std=c++20", "-fobjc-arc", "-shared", "-mmacosx-version-min=15.0",
                   "-framework", "Metal", "-framework", "Foundation", str(SOURCE), "-o", str(part)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"could not build rigel's native core. This needs Apple's command line tools: xcode-select --install\n{done.stderr}")
        part.replace(CORE)
    return CORE


if __name__ == "__main__":
    print(build(force=True))
