"""Normalise product meshes to GLB (x forward, y left, z up, metres) for the web viewer.

Sources are public, permissively licensed product models (see assets/asset_sources.json).
TI IWR6843ISK and Qorvo DWM3001CDK have no official CAD; they are built procedurally from
their published board dimensions and marked as such.
"""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "assets"
OUT = ROOT / "webapp" / "static" / "models"
T = trimesh.transformations


def load(p, scale=1.0):
    m = trimesh.load(A / p, force="mesh")
    m.apply_scale(scale)
    return m


def decimate(m, faces):
    if len(m.faces) <= faces:
        return m
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    o = o.simplify_quadric_decimation(faces)
    return trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles))


def color(m, rgb):
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile([*rgb, 255], (len(m.faces), 1)))
    return m


def centered(m):
    m.apply_translation(-m.bounds.mean(0))
    return m


def d455():
    m = centered(decimate(load("sensors/d455.stl", 0.001), 3000))
    # Intel mesh: long axis x, depth z -> body frame: lens looks along +x, long axis y
    m.apply_transform(np.array([[0, 0, -1, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]]))
    return color(m, (60, 60, 70))


def mid360():
    m = centered(decimate(load("sensors/mid360.stl", 0.001), 4000))
    return color(m, (40, 40, 45))


def zivid():
    m = centered(load("sensors/zivid_2_plus.stl"))
    return color(m, (200, 200, 205))


def mount(m, xyz, rpy_deg):
    r = np.radians(rpy_deg)
    M = T.euler_matrix(r[0], r[1], r[2], "sxyz")
    M[:3, 3] = xyz
    m = m.copy()
    m.apply_transform(M)
    return m


def jackal():
    swap = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # mesh (x,y,z) -> (z,x,y)
    base = load("robots/jackal-base.stl")
    base.apply_transform(swap)
    fend = load("robots/jackal-fenders.stl")
    fend.apply_transform(swap)
    parts = [color(base, (35, 35, 35)), color(fend, (240, 190, 30))]
    for x in (-0.131, 0.131):
        for y in (-0.187, 0.187):
            w = load("robots/jackal-wheel.stl")
            w.apply_transform(T.rotation_matrix(np.pi / 2, [1, 0, 0]))
            w.apply_translation([x, y, 0.098])
            parts.append(color(w, (20, 20, 20)))
    z0 = min(p.bounds[0, 2] for p in parts)
    for p in parts:
        p.apply_translation([0, 0, -z0])
    mast = trimesh.creation.cylinder(radius=0.015, height=0.42)
    mast.apply_translation([0, 0, 0.25 + 0.21])
    parts.append(color(mast, (120, 120, 120)))
    parts.append(mount(mid360(), [0, 0, 0.70], [0, 0, 0]))
    parts.append(mount(d455(), [0.20, 0, 0.52], [0, -40, 0]))
    return trimesh.util.concatenate(parts)


def x500():
    frame = decimate(load("robots/x500_NXP-HGD-CF.dae"), 12000)
    frame.apply_translation([0, 0, 0.12])
    parts = [color(frame, (30, 30, 30))]
    for i, (sx, sy) in enumerate([(1, 1), (-1, -1), (1, -1), (-1, 1)]):
        mot = load("robots/x500_5010Bell.dae")
        mot.apply_translation([sx * 0.177, sy * 0.177, 0.15])
        parts.append(color(mot, (180, 180, 180)))
        prop = centered(decimate(load("robots/x500_1345_prop_ccw.stl" if i % 2 else "robots/x500_1345_prop_cw.stl"), 2000))
        prop.apply_translation([sx * 0.177, sy * 0.177, 0.18])
        parts.append(color(prop, (90, 90, 95)))
    z0 = min(p.bounds[0, 2] for p in parts)
    for p in parts:
        p.apply_translation([0, 0, -z0 - 0.26])        # origin = body centre (0.26 m above the skids)
    parts.append(mount(d455(), [0.12, 0, -0.05], [0, 30, 0]))
    return trimesh.util.concatenate(parts)


def crane_head():
    body = color(trimesh.creation.box([0.6, 0.6, 0.4]), (230, 120, 20))
    cam = zivid()
    cam.apply_transform(T.rotation_matrix(np.pi / 2, [0, 1, 0]))     # lens down
    cam.apply_translation([0, 0, -0.25])
    return trimesh.util.concatenate([body, cam])


def board(size, chip, rgb, antenna=None):
    """Procedural development board: PCB slab + module/antenna blocks (dimensions from datasheets)."""
    pcb = color(trimesh.creation.box(size), rgb)
    parts = [pcb]
    c = color(trimesh.creation.box(chip[0]), (30, 30, 30))
    c.apply_translation(chip[1])
    parts.append(c)
    if antenna:
        a = color(trimesh.creation.box(antenna[0]), (210, 170, 60))
        a.apply_translation(antenna[1])
        parts.append(a)
    return trimesh.util.concatenate(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = {
        "jackal.glb": jackal(),
        "x500.glb": x500(),
        "crane_head.glb": crane_head(),
        # IWR6843ISK: ~ 60 x 74 mm EVM board, antennas on the front face (body x = boresight)
        "iwr6843isk.glb": board([0.0016, 0.074, 0.060], ([0.003, 0.012, 0.012], [-0.002, 0.0, -0.015]),
                                (20, 110, 40), ([0.001, 0.03, 0.02], [0.0013, 0.0, 0.012])),
        # DWM3001CDK: ~ 48 x 28 mm board with DWM3001C module
        "dwm3001cdk.glb": board([0.048, 0.028, 0.0016], ([0.019, 0.026, 0.003], [0.008, 0.0, 0.002]), (25, 25, 120)),
        "d455.glb": d455(), "mid360.glb": mid360(), "zivid2plus.glb": zivid(),
    }
    for name, m in models.items():
        m.export(OUT / name)
        print(f"{name:18s} {len(m.faces):7d} faces  extents {np.round(m.extents, 3).tolist()}")
    sources = {
        "jackal.glb": {"source": "https://github.com/jackal/jackal (jackal_description meshes)", "license": "BSD-3-Clause",
                       "status": "official product mesh"},
        "x500.glb": {"source": "https://github.com/PX4/PX4-gazebo-models (x500_base meshes)", "license": "BSD-3-Clause",
                     "status": "official PX4 model of the Holybro X500 (decimated)"},
        "d455.glb": {"source": "https://github.com/IntelRealSense/realsense-ros (realsense2_description d455.stl)",
                     "license": "Apache-2.0", "status": "official product mesh"},
        "mid360.glb": {"source": "Livox Mid-360 mesh from open-source simulation package (pb_rm_simulation)", "license": "MIT",
                       "status": "community mesh of the product"},
        "zivid2plus.glb": {"source": "https://github.com/zivid/zivid-ros (zivid_description)", "license": "BSD-3-Clause",
                           "status": "official product mesh"},
        "crane_head.glb": {"source": "procedural sensor-head enclosure + official Zivid mesh", "status": "design model"},
        "iwr6843isk.glb": {"source": "procedural from TI board dimensions", "status": "PROCEDURAL - no official CAD published"},
        "dwm3001cdk.glb": {"source": "procedural from Qorvo board dimensions", "status": "PROCEDURAL - no official CAD published"},
        "scan_pattern": {"source": "Livox Mid-360 non-repetitive pattern CSV (Livox laser simulation)", "license": "MIT"},
    }
    with open(A / "asset_sources.json", "w") as f:
        json.dump(sources, f, indent=1)


if __name__ == "__main__":
    main()
