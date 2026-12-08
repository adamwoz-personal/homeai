# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Is the live phone path up? Phone -> wss://<relay>/app -> ALB -> nginx -> relay -> home gateway, end to end.

Uses no login: does the Noise handshake against home's real public key (so it proves it reached *our* home, not
just the relay) and sends the pre-auth "ping", timing the round trip. Changes nothing, reads only the public key.
Usage: .venv/bin/python tools/remote/probe_live_relay.py [--pings 10]
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homeai.remote import keys  # noqa: E402
from homeai.remote.client import Phone  # noqa: E402


async def probe(pings: int) -> int:
    relay = keys.relay_url()
    t0 = time.perf_counter()
    async with Phone(relay, keys.noise_public(keys.noise_private())) as phone:
        print(f"handshake with home via {relay}: {(time.perf_counter() - t0) * 1000:.0f} ms")
        rtts = []
        for _ in range(pings):
            t = time.perf_counter()
            await phone.send("ping", {})
            msg = await phone.recv()
            if msg.get("type") != "pong":
                print(f"FAIL: expected pong, got {msg.get('type')}")
                return 1
            rtts.append((time.perf_counter() - t) * 1000)
    print(f"ping x{pings}: median {statistics.median(rtts):.0f} ms, max {max(rtts):.0f} ms\nOK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pings", type=int, default=10)
    return asyncio.run(probe(ap.parse_args(argv).pings))


if __name__ == "__main__":
    raise SystemExit(main())
