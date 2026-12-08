# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Why do the desktop and phone renders differ? (tools/avatar/golden_web.py --save DIR, then this on DIR)

For each pose: raw tour.compare, the same after a 3x3 box blur (dot placement differences between rasterisers
vanish, missing or extra features don't), the brightness ratio, and the blurred compare against a *different* pose
(what a real mismatch looks like). Usage: .venv/bin/python tools/avatar/inspect_golden_web_diff.py DIR
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homeai.avatar import tour  # noqa: E402


def blur(a):
    a = a.astype(np.float32)
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = sum(p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)) / 9
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


d = Path(sys.argv[1])
poses = sorted(p.name[:-12] for p in d.glob("*-desktop.png"))
img = {(p, k): np.asarray(Image.open(d / f"{p}-{k}.png").convert("RGB")) for p in poses for k in ("desktop", "web")}
for p in poses:
    a, b = img[p, "desktop"], img[p, "web"]
    other = next(q for q in poses if q != p)
    print(f"{p:<10} raw {tour.compare(a, b)['mean']:.2f}/{tour.compare(a, b)['bad_share']:.4f}  "
          f"blur {tour.compare(blur(a), blur(b))}  light {b.mean() / max(a.mean(), 1e-6):.3f}  "
          f"vs {other}: {tour.compare(blur(a), blur(img[other, 'web']))['mean']:.2f}")
