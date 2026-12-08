# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Bake the desktop face for the phone (ANDROID_APP_V1_PLAN step 5): ``face.json`` + ``face.bin``.

The phone (avatar_web/avatar.js) does not rebuild the stipple or the hair: it gets the very buffers ``FaceRenderer``
uploads, the rig fields, the geometry and the shaders, and only runs the per-frame motion. So a look change on the
desktop reaches the phone by re-exporting, and the golden test (tools/avatar/golden_web.py) can demand the same
pixels.

``face.bin`` is little-endian arrays back to back; ``face.json`` says where each starts (bytes) and how many values
it holds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import facegl, rig

CONSTANTS = ("HAIR_SPREAD", "HAIR_DROP", "HAIR_GRAVITY", "HAIR_WIND", "HAIR_PULSE_HZ", "HAIR_PULSE_SAMPLES",
             "HAIR_PULSE_SPEED", "HAIR_SWELL_OMEGA", "HEAD_DEPTH", "DOT_SPRITE", "SHIMMER_PX")
FORMAT = 1


def build(asset, hair: bool = True, zoom: float = facegl.ZOOM) -> tuple[dict, bytes]:
    """(meta, bin) for ``asset``: exactly what FaceRenderer.__init__ computes."""
    idx, attrs = facegl.face_buffers(asset)
    spacing = facegl.point_spacing(asset.xy)
    layout = facegl.asset_hair(asset, spacing) if hair else np.zeros((0, 11), dtype=np.float32)
    deformer = rig.Deformer(asset.verts, asset.fields)
    geo = facegl.head_geometry(asset.verts)
    windows = facegl.eye_windows(asset.verts, asset.xy, attrs[:len(asset.xy), 8])
    arrays = {"face_idx": np.ascontiguousarray(idx, dtype="<i4"),
              "face_attrs": np.ascontiguousarray(attrs, dtype="<f4"),
              "hair": np.ascontiguousarray(layout, dtype="<f4"),
              "rest": np.ascontiguousarray(deformer.rest, dtype="<f4"),
              "fields": np.ascontiguousarray(deformer.stack, dtype="<f4")}
    blob, where = bytearray(), {}
    for name, a in arrays.items():
        where[name] = {"offset": len(blob), "count": int(a.size)}
        blob += a.tobytes()
    meta = {"format": FORMAT, "version": asset.version, "side": float(asset.image_size[0]), "zoom": float(zoom),
            "spacing": float(spacing), "field_names": list(deformer.names),
            "geo": {"pivot": [float(v) for v in geo["pivot"]], "face_h": float(geo["face_h"])},
            "windows": [[float(v) for v in w] for w in windows],
            "constants": {k: float(getattr(facegl, k)) for k in CONSTANTS},
            "shaders": {"face_vertex": facegl.FACE_VERTEX, "hair_vertex": facegl.HAIR_VERTEX,
                        "dot_fragment": facegl.DOT_FRAGMENT},
            "arrays": where}
    return meta, bytes(blob)


def write(asset, out_dir: Path, hair: bool = True) -> dict:
    meta, blob = build(asset, hair)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "face.bin").write_bytes(blob)
    (out_dir / "face.json").write_text(json.dumps(meta))
    return meta


def frame_json(frame, t: float, hair_wave: float | None = None) -> dict:
    """A scene Frame as avatar.js's ``draw`` takes it (golden frames)."""
    return {"t": t, "state": frame.state, "openness": frame.openness, "colour": list(frame.colour),
            "hair_colour": list(frame.hair_colour or frame.colour), "params": dict(frame.params),
            "low": frame.low, "high": frame.high, "ripple": frame.ripple, "swirl": frame.swirl, "ring": frame.ring,
            "ring_amp": frame.ring_amp, "base_glow": frame.base_glow, "hair_wave": hair_wave}
