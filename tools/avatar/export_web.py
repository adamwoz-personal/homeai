# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Export Jarvis's face for the phone app (ANDROID_APP_V1_PLAN step 5).

Writes face.json + face.bin (homeai/avatar/web_export.py) and copies avatar_web/{avatar.js,index.html} next to them,
so DIR is the complete page the app bundles.

Usage:
  .venv/bin/python tools/avatar/export_web.py ~/src/homeai-android/app/src/main/assets/avatar        # Adam's face
  .venv/bin/python tools/avatar/export_web.py DIR --synthetic                                         # test face
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from homeai.avatar import assets, tour, web_export  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    asset = tour.golden_asset() if a.synthetic else assets.load_current()
    if asset is None:
        raise SystemExit("no current face asset")
    meta = web_export.write(asset, a.out)
    for name in ("avatar.js", "index.html"):
        shutil.copy(REPO / "avatar_web" / name, a.out / name)
    size = sum((a.out / n).stat().st_size for n in ("face.json", "face.bin", "avatar.js", "index.html"))
    print(f"face {meta['version']}: {meta['arrays']['face_idx']['count'] // 3} face points, "
          f"{meta['arrays']['hair']['count'] // 11} hair points, {size / 1024:.0f} KiB -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
