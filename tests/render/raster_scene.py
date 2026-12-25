# SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
# SPDX-License-Identifier: Apache-2.0
"""What the rasterizer's render tests share: scenes of boxes and lamps, and rendering one."""

import base64
import json
import math
import struct
import subprocess
import sys


def box(lo, hi, inward=False):
    """The 6 faces of a box, facing out (or in, for a room): positions, normals, indices."""
    positions, normals, indices = [], [], []
    for axis in range(3):
        for side in (0, 1):
            n    = [0.0, 0.0, 0.0]
            n[axis] = (1.0 if side else -1.0) * (-1.0 if inward else 1.0)
            u, v = (axis + 1) % 3, (axis + 2) % 3
            base = len(positions)
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis], p[u], p[v] = (hi if side else lo)[axis], (hi if a else lo)[u], (hi if b else lo)[v]
                positions.append(p)
                normals.append(n)
            quad = [0, 1, 2, 0, 2, 3] if n[axis] > 0.0 else [0, 2, 1, 0, 3, 2]
            indices += [base + i for i in quad]
    return positions, normals, indices


def matt(color, emission=0.0):
    """A material that only scatters: no highlight, so what it sends back is albedo x irradiance / pi."""
    m = {"pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
         "extensions": {"KHR_materials_specular": {"specularFactor": 0.0}}}
    if emission > 0.0:
        m["emissiveFactor"] = [1.0, 1.0, 1.0]
        m["extensions"]["KHR_materials_emissive_strength"] = {"emissiveStrength": emission}
    return m


def look_at(eye, at):
    """A camera node's matrix, column by column."""
    def unit(a):
        n = math.sqrt(sum(x * x for x in a))
        return [x / n for x in a]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    back  = unit([e - t for e, t in zip(eye, at)])
    right = unit(cross([0.0, 1.0, 0.0] if abs(back[1]) < 0.99 else [0.0, 0.0, -1.0], back))
    return [*right, 0.0, *cross(back, right), 0.0, *back, 0.0, *eye, 1.0]


def scene(objects, lamps, eye, at, yfov=0.9):
    """A glTF scene: `objects` as (geometry, material), `lamps` as (position, KHR_lights_punctual light)."""
    data, views, accessors, meshes, materials, nodes = b"", [], [], [], [], []

    def accessor(blob, component, count, kind, extra):
        nonlocal data
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(blob)})
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": count, "type": kind, **extra})
        data += blob + b"\0" * (-len(blob) % 4)
        return len(accessors) - 1

    for (positions, normals, indices), material in objects:
        p = accessor(b"".join(struct.pack("<3f", *v) for v in positions), 5126, len(positions), "VEC3",
                     {"min": [min(c) for c in zip(*positions)], "max": [max(c) for c in zip(*positions)]})
        n = accessor(b"".join(struct.pack("<3f", *v) for v in normals), 5126, len(normals), "VEC3", {})
        i = accessor(b"".join(struct.pack("<H", v) for v in indices), 5123, len(indices), "SCALAR", {})
        materials.append(material)
        meshes.append({"primitives": [{"attributes": {"POSITION": p, "NORMAL": n}, "indices": i, "material": len(materials) - 1}]})
        nodes.append({"mesh": len(meshes) - 1})
    nodes.append({"camera": 0, "matrix": look_at(eye, at)})
    for k, (position, _) in enumerate(lamps):
        nodes.append({"translation": list(position), "extensions": {"KHR_lights_punctual": {"light": k}}})
    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_lights_punctual", "KHR_materials_specular", "KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "cameras": [{"type": "perspective", "perspective": {"yfov": yfov, "znear": 0.05, "zfar": 500.0}}],
        "meshes": meshes,
        "materials": materials,
        "buffers": [{"byteLength": len(data), "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if lamps:
        gltf["extensions"] = {"KHR_lights_punctual": {"lights": [light for _, light in lamps]}}
    return gltf


def render(exe, folder, name, gltf, size, frames, *options, env=("--envSystem", "2")):
    """Render `gltf` with the rasterizer; the linear image as (width, height, flat RGB list)."""
    from volume_scatter_punctual import read_hdr
    scene_path, image_path = (folder / f"{name}.gltf").resolve(), (folder / f"{name}.hdr").resolve()
    scene_path.write_text(json.dumps(gltf))
    image_path.unlink(missing_ok=True)
    cmd = [str(exe), "--headless", "--size", str(size[0]), str(size[1]), "--scenefile", str(scene_path), *env,
           "--renderSystem", "1", "--frames", str(frames), "--output", str(image_path), *options]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not image_path.exists():
        sys.exit(f"render failed ({result.returncode}): {' '.join(cmd)}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    return read_hdr(image_path)
