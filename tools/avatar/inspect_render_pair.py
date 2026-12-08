# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Compare the desktop renders of two golden_web.py --save runs (e.g. AMD GPU vs Mesa software), to measure how much
two correct rasterisers differ on this face. Usage: inspect_render_pair.py DIR_A DIR_B [KIND=desktop|web]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homeai.avatar import tour  # noqa: E402

a, b = Path(sys.argv[1]), Path(sys.argv[2])
kb = sys.argv[3] if len(sys.argv) > 3 else "desktop"
for f in sorted(a.glob("*-desktop.png")):
    pose = f.name[:-12]
    x = np.asarray(Image.open(f).convert("RGB"))
    y = np.asarray(Image.open(b / f"{pose}-{kb}.png").convert("RGB"))
    r = tour.compare(x, y)
    print(f"{pose:<10} mean {r['mean']:.2f} bad {r['bad_share']:.4f} light {y.mean() / max(x.mean(), 1e-6):.3f}")
