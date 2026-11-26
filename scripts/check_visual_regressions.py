#!/usr/bin/env python3
"""Summarize a VIctory gameplay log and fail on known visual/stability regressions."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FPS = re.compile(r"(?P<fps>[0-9.]+) fps, (?P<ms>[0-9.]+) ms/frame")

HARD_FAILURES = {
    "missing pipeline methods": "pipeline creation method that is not implemented",
    "untranslated shaders": "shader does not translate",
    "capped view heap": "host view heap capped",
    "null view slots": "views past it read a null slot",
    "exceptions": "first-chance exception",
    "host GPU failures": "host GPU failure",
}

SOFT_WARNINGS = {
    "texture re-uploads": "changed after its upload with nothing to tell of it",
    "texture room waits": "the card has no room for more",
    "host memory pressure": "host memory pressure",
}


def read_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return ANSI.sub("", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--min-fps", type=float, default=0.0)
    args = parser.parse_args()

    text = read_log(args.log)
    text = re.sub(r"\s+", " ", text)
    failed = False
    print(f"log: {args.log}")

    for label, needle in HARD_FAILURES.items():
        count = text.count(needle)
        print(f"{label}: {count}")
        failed |= count != 0

    for label, needle in SOFT_WARNINGS.items():
        print(f"{label}: {text.count(needle)}")

    samples = [(float(m.group("fps")), float(m.group("ms"))) for m in FPS.finditer(text)]
    if samples:
        tail = samples[-10:]
        print(f"last FPS samples: {', '.join(f'{fps:.1f}' for fps, _ in tail)}")
        print(f"last frame time: {tail[-1][1]:.1f} ms")
        if args.min_fps > 0 and tail[-1][0] < args.min_fps:
            print(f"last sample is below requested {args.min_fps:.1f} FPS")
            failed = True
    else:
        print("last FPS samples: none")
        failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
