#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
# SPDX-License-Identifier: Apache-2.0
"""Render test: the rasterizer's bounced light holds its energy and stays in its room.

The camera is in a closed room. First its walls glow and send back a share of what they receive, so each
point of them must show emission / (1 - albedo): the glow, its first bounce, the bounce of that and so on.
Too low and bounces are lost, too high and they feed on themselves. Then the same walls are dark and only
the sky outside is bright: none of it may get in. Last a floor lies in the open, where the sky must light
it as it does with no probes.

Needs a Vulkan device with ray queries and a built renderer; uses only the Python standard library.

  python tests/render/raster_bounced_light.py --exe _bin/Release/vk_gltf_renderer.exe
"""

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from raster_scene import box, matt, render, scene

SIZE     = (160, 90)
FRAMES   = 300
ALBEDO   = 0.6
EMISSION = 0.5
SKY      = ("--envSystem", "0")


def room(material):
    """Walls 20 cm thick round a room 6 x 3 x 6 m, as six slabs: closed, and solid seen from outside."""
    lo, hi, t = (-3.0, 0.0, -3.0), (3.0, 3.0, 3.0), 0.2
    slabs = []
    for axis in range(3):
        for side in (0, 1):
            a, b = [v - t for v in lo], [v + t for v in hi]
            a[axis], b[axis] = (hi[axis], hi[axis] + t) if side else (lo[axis] - t, lo[axis])
            slabs.append((box(a, b), material))
    return slabs


def mean(image):
    return sum(image[2]) / len(image[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "raster_bounced_light")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    grey  = (ALBEDO,) * 3
    lamp  = [((0.0, 1.5, 0.0), {"type": "point", "intensity": 1e-6})]
    glow  = scene(room(matt(grey, EMISSION)), lamp, (0.5, 1.6, 1.5), (-1.0, 1.2, -3.0))
    dark  = scene(room(matt(grey)), lamp, (0.5, 1.6, 1.5), (-1.0, 1.2, -3.0))
    floor = scene([(box((-40.0, -0.5, -40.0), (40.0, 0.0, 40.0)), matt(grey))], lamp, (0.0, 1.6, 0.0), (0.0, 0.0, -1.5))
    # no ambient occlusion: it darkens a corner once more on purpose
    jobs = {
        "glow":     (glow, ("--rasterAoRays", "0", "--rasterGi", "4096"), ("--envSystem", "2")),
        "dark":     (dark, ("--rasterAoRays", "0", "--rasterGi", "4096"), SKY),
        "leak":     (dark, ("--rasterAoRays", "0", "--rasterGi", "0"), SKY),
        "open":     (floor, ("--rasterAoRays", "0", "--rasterGi", "4096"), SKY),
        "open_off": (floor, ("--rasterAoRays", "0", "--rasterGi", "0"), SKY),
    }
    with ThreadPoolExecutor(2) as pool:
        images = dict(zip(jobs, pool.map(lambda n: render(args.exe.resolve(), args.out, n, jobs[n][0], SIZE, FRAMES,
                                                          *jobs[n][1], env=jobs[n][2]), jobs)))
    failures = 0

    def check(ok, message):
        nonlocal failures
        failures += not ok
        print(("PASS  " if ok else "FAIL  ") + message)

    expected = EMISSION / (1.0 - ALBEDO)
    glowing  = sorted(images["glow"][2])
    check(abs(mean(images["glow"]) - expected) <= 0.03 * expected, f"a glowing room settles at {mean(images['glow']):.4f}, {expected:.4f} expected")
    check(glowing[len(glowing) // 50] > 0.9 * expected and glowing[-len(glowing) // 50] < 1.1 * expected,
          f"evenly: {glowing[len(glowing) // 50]:.4f} to {glowing[-len(glowing) // 50]:.4f} but for 2% each way")
    check(mean(images["dark"]) <= 0.01 * mean(images["leak"]),
          f"the sky stays out of a closed room: {mean(images['dark']):.5f}, {mean(images['leak']):.4f} without probes")
    check(abs(mean(images["open"]) - mean(images["open_off"])) <= 0.05 * mean(images["open_off"]),
          f"and lights an open floor in full: {mean(images['open']):.4f}, {mean(images['open_off']):.4f} without probes")
    print(f"{failures} failure(s); images in {args.out.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
