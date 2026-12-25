#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
# SPDX-License-Identifier: Apache-2.0
"""Render test: the rasterizer's light culling loses no light.

Light adds up, so a floor lit by many lamps at once must look like the sum of it lit by a few of them at a
time. One image holds the same floor several times side by side: once under all the lamps, then once under
each batch of them, seen by an orthographic camera so that every copy covers the same pixels. A batch fits
any cluster's list with a traced shadow each (shaders/light_clusters.h.slang); all at once are listed
strongest first and share shadows. The front row is bare, where the two must match at every pixel; the
back one has pillars, where the lamps that share a shadow only match on average.

Needs a Vulkan device with ray queries and a built renderer; uses only the Python standard library.

  python tests/render/raster_many_lights.py --exe _bin/Release/vk_gltf_renderer.exe
"""

import argparse
import random
import sys
import tempfile
from pathlib import Path

from raster_scene import box, matt, render, scene

BATCH   = 9
BATCHES = 4
PITCH   = 24.0  # metres from one floor to the next: further than any lamp reaches past its own
SCALE   = 4     # pixels a metre
FLOOR   = 5.0   # a floor's half width
WIDTH   = int(PITCH * (BATCHES + 1) * SCALE)
HEIGHT  = 180


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "raster_many_lights")
    parser.add_argument("options", nargs="*", help="more options for the renderer, after --")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng   = random.Random(3)
    lamps = [((rng.uniform(-4.5, 4.5), rng.uniform(0.8, 3.0), rng.uniform(-4.5, 4.5)),
              {"type": "point", "intensity": rng.uniform(2.0, 20.0), "range": rng.uniform(4.0, 9.0),
               "color": [rng.uniform(0.3, 1.0) for _ in range(3)]}) for _ in range(BATCH * BATCHES)]
    objects, placed = [], []
    left = -0.5 * PITCH * BATCHES
    for z, pillars in ((12.0, False), (-12.0, True)):
        for tile in range(BATCHES + 1):
            x = left + PITCH * tile
            objects.append((box((x - FLOOR, -0.001, z - FLOOR), (x + FLOOR, 0.0, z + FLOOR)), matt((0.7, 0.7, 0.7))))
            if pillars:
                objects += [(box((x + a - 0.3, 0.0, z + b - 0.3), (x + a + 0.3, 2.5, z + b + 0.3)), matt((0.6, 0.6, 0.6)))
                            for a in (-3.0, 0.0, 3.0) for b in (-3.0, 0.0, 3.0)]
            chosen = lamps if tile == 0 else lamps[(tile - 1) * BATCH:tile * BATCH]
            placed += [((p[0] + x, p[1], p[2] + z), light) for p, light in chosen]

    # looking down at 45 degrees: the floors lie across the view's depth too
    gltf = scene(objects, placed, (0.0, 40.0, 40.0), (0.0, 0.0, 0.0))
    gltf["cameras"] = [{"type": "orthographic", "orthographic": {"xmag": WIDTH / SCALE / 2, "ymag": HEIGHT / SCALE / 2,
                                                                 "znear": 1.0, "zfar": 120.0}}]
    width, height, image = render(args.exe.resolve(), args.out, "floors", gltf, (WIDTH, HEIGHT), 2, *args.options)

    failures = 0
    step     = int(PITCH * SCALE)
    for name, rows, worst, mean in (("pillars", range(0, height // 2), None, 0.02), ("bare", range(height // 2, height), 0.02, 0.002)):
        together, summed = [], []
        for y in rows:
            for x in range(step):
                tiles = [image[3 * (y * width + x + step * t):3 * (y * width + x + step * t) + 3] for t in range(BATCHES + 1)]
                if sum(tiles[0]) > 0.0:
                    together += tiles[0]
                    summed += [sum(c) for c in zip(*tiles[1:])]
        level  = sum(summed) / max(len(summed), 1)
        off    = abs(sum(together) - sum(summed)) / max(sum(summed), 1e-9)
        # (against the pixel's brightest channel, whose exponent the .hdr's 8 bits are shared by)
        bright = [max(summed[i:i + 3]) for i in range(0, len(summed), 3)]
        far    = max((abs(a - b) / bright[i // 3] for i, (a, b) in enumerate(zip(together, summed))), default=0.0)
        ok     = level > 0.05 and off <= mean and (worst is None or far <= worst)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:8s} {len(summed) // 3} pixels, mean {level:.4f}; {BATCH * BATCHES} lamps at once "
              f"against {BATCH} at a time: {100 * off:.2f}% off overall, {100 * far:.1f}% at the worst pixel")
    print(f"{failures} failure(s); image in {args.out.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
