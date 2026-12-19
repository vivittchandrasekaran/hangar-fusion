"""Normalise product meshes to GLB (x forward, y left, z up, metres) for the web viewer.

Sources are public, permissively licensed product models (see assets/asset_sources.json).
TI IWR6843ISK uses TI's official STEP model (design package SWRR164). Products without any
published CAD (Qorvo DWM3001CDK, SICK DL100/AFM60 and Movella MTi-630R as downloaded here) are
RECONSTRUCTED from their published dimensions/features and labelled as such in asset_sources.json.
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
    parts.append(mount(dwm3001cdk(), [0.0, 0.0, 0.08], [0, 0, 0]))        # UWB tag (robots.yaml mount)
    return trimesh.util.concatenate(parts)


def crane_head():
    """Custom sensor-head frame (a fabricated structure, BOM line 'Sensor head frame and enclosure'):
    open aluminium frame 0.6 x 0.6 x 0.4 m with four lift points for the four-fall reeving, carrying the
    OFFICIAL Zivid 2+ mesh (lens down), the MTi-630R, the Jetson AGX Orin box and the LiFePO4 battery."""
    parts = []
    a, h, r = 0.30, 0.20, 0.015
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(box([2 * r, 2 * r, 2 * h], [sx * a, sy * a, 0], (180, 180, 185)))      # posts
            parts.append(cyl(0.03, 0.02, [sx * a, sy * a, h + 0.01], (230, 120, 20)))          # lift eyes
    for z in (-h, h):
        for s_ in (-1, 1):
            parts.append(box([2 * a, 2 * r, 2 * r], [0, s_ * a, z], (180, 180, 185)))
            parts.append(box([2 * r, 2 * a, 2 * r], [s_ * a, 0, z], (180, 180, 185)))
    parts.append(box([0.56, 0.56, 0.006], [0, 0, -0.12], (90, 90, 95)))                        # base plate
    parts.append(box([0.32, 0.17, 0.12], [-0.08, 0.15, 0.0], (30, 60, 30)))                    # LiFePO4 pack
    parts.append(box([0.11, 0.11, 0.07], [0.15, 0.12, -0.08], (60, 60, 60)))                   # Jetson AGX Orin
    imu = mti630r()
    imu.apply_translation([0.15, -0.12, -0.105])
    parts.append(imu)
    cam = zivid()
    cam.apply_transform(T.rotation_matrix(np.pi / 2, [0, 1, 0]))     # lens down
    cam.apply_translation([0, 0, -0.25])
    parts.append(cam)
    return trimesh.util.concatenate(parts)


def box(ext, xyz, rgb):
    b = trimesh.creation.box(ext)
    b.apply_translation(xyz)
    return color(b, rgb)


def cyl(r, h, xyz, rgb, axis="z", sections=32):
    c = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    if axis == "x":
        c.apply_transform(T.rotation_matrix(np.pi / 2, [0, 1, 0]))
    elif axis == "y":
        c.apply_transform(T.rotation_matrix(np.pi / 2, [1, 0, 0]))
    c.apply_translation(xyz)
    return color(c, rgb)


def iwr6843isk():
    """OFFICIAL TI geometry: PROC073D.step from TI design package SWRR164 (xWR6843ISK Rev D, IWR variant),
    tessellated with gmsh and decimated to 24 k faces. Body frame: +x = antenna boresight."""
    m = load("sensors/iwr6843isk_PROC073D_TI.stl", 0.001)
    m.apply_translation(-m.bounds.mean(0) * np.array([1, 1, 0]))
    zc = m.triangles_center[:, 2]
    rgb = np.where((zc > 0.00002)[:, None] & (zc < 0.0002)[:, None], [200, 160, 60], [25, 25, 28])
    rgb = np.where((np.abs(zc) <= 0.00002)[:, None], [170, 30, 30], rgb)      # PCB faces (TI EVM red solder mask)
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.c_[rgb, np.full(len(rgb), 255)].astype(np.uint8))
    m.apply_transform(T.rotation_matrix(np.pi / 2, [0, 1, 0]))                 # board normal (+z) -> +x
    return m


def dwm3001cdk():
    """RECONSTRUCTED (no official CAD published): board with the features listed in the Qorvo DWM3001CDK
    product brief - DWM3001C module (antenna end overhanging), two micro-USB ports (J-Link and module USB),
    26-pin Raspberry Pi header, battery connector, reset/user buttons and LEDs. Outline approximate."""
    L, W, t = 0.056, 0.034, 0.0016
    parts = [box([L, W, t], [0, 0, 0], (25, 25, 25))]                           # black PCB
    parts.append(box([0.0254, 0.0190, 0.0026], [0.0135, 0.0, 0.0021], (190, 190, 195)))   # module shield can
    parts.append(box([0.0080, 0.0190, 0.0008], [0.0300, 0.0, 0.0012], (240, 240, 240)))   # module antenna area
    for y in (-0.010, 0.006):
        parts.append(box([0.006, 0.0075, 0.0028], [-L / 2 + 0.003, y, 0.0022], (200, 200, 205)))  # micro-USB
    for i in range(13):
        for j in range(2):
            parts.append(box([0.0006, 0.0006, 0.006], [-0.017 + i * 0.00254, W / 2 - 0.004 - j * 0.00254, -0.0038],
                             (210, 180, 60)))                                   # 2x13 header pins (underside)
    parts.append(box([0.033, 0.0051, 0.0085], [-0.0018, W / 2 - 0.0053, -0.0051], (20, 20, 20)))  # header body
    parts.append(box([0.008, 0.006, 0.006], [-0.012, -W / 2 + 0.004, 0.0038], (240, 240, 235)))  # battery JST
    for x in (-0.004, 0.002):
        parts.append(box([0.004, 0.004, 0.0018], [x, -0.012, 0.0017], (120, 120, 120)))          # buttons
    for k, c in enumerate([(220, 40, 40), (40, 200, 60), (40, 90, 230), (230, 200, 40)]):
        parts.append(box([0.0016, 0.0008, 0.0006], [-0.016 + k * 0.003, 0.0045, 0.0011], c))     # LEDs
    parts.append(box([0.007, 0.007, 0.001], [-0.012, -0.002, 0.0013], (30, 30, 30)))            # J-Link MCU
    return trimesh.util.concatenate(parts)


def dl100():
    """RECONSTRUCTED from the SICK DL100 datasheet dimension drawing: aluminium die-cast housing
    69.4 x 82.5 x 100.2 mm (119.9 mm with connector), PMMA front window. +x = laser axis."""
    parts = [box([0.1002, 0.0694, 0.0825], [0, 0, 0], (40, 90, 160)),          # SICK blue housing
             box([0.003, 0.050, 0.060], [0.0516, 0, 0.004], (25, 25, 30)),      # PMMA window
             cyl(0.007, 0.0197, [-0.0600, 0.02, -0.025], (150, 150, 155), "x"),  # M12 connectors
             cyl(0.007, 0.0197, [-0.0600, -0.02, -0.025], (150, 150, 155), "x"),
             box([0.06, 0.003, 0.025], [-0.01, 0.0362, 0.02], (230, 230, 230))]  # label/display strip
    return trimesh.util.concatenate(parts)


def reflector():
    """Reflector plate for the DL100 (diamond-grade reflective foil on a 749 x 749 mm plate, RECONSTRUCTED)."""
    return trimesh.util.concatenate([box([0.005, 0.749, 0.749], [0, 0, 0], (235, 235, 235)),
                                     box([0.006, 0.70, 0.70], [0.0006, 0, 0], (250, 200, 60))])


def afm60():
    """RECONSTRUCTED from the SICK AFM60 datasheet class: 60 mm servo-flange housing, solid shaft,
    radial M12 connector. Body length approximate. +x = shaft axis."""
    return trimesh.util.concatenate([
        cyl(0.030, 0.045, [0, 0, 0], (40, 90, 160), "x"),
        cyl(0.0295, 0.004, [0.0245, 0, 0], (170, 170, 175), "x"),                # flange
        cyl(0.005, 0.010, [0.0315, 0, 0], (200, 200, 205), "x"),                 # shaft
        cyl(0.007, 0.018, [-0.010, 0, -0.035], (150, 150, 155), "z"),            # radial M12 connector
    ])


def mti630r():
    """RECONSTRUCTED from the Movella MTi-630R product page dimensions 56.5 x 40.9 x 24.75 mm
    (IP68 aluminium enclosure) with its circular connector."""
    return trimesh.util.concatenate([
        box([0.0565, 0.0409, 0.02475], [0, 0, 0], (200, 110, 30)),
        cyl(0.006, 0.012, [-0.034, 0, 0], (60, 60, 60), "x"),
        box([0.030, 0.020, 0.0005], [0.005, 0, 0.0126], (240, 240, 240)),       # label
    ])


def heisha_pad():
    """RECONSTRUCTED contact-charging landing pad (HEISHA C500 class): square pad with contact strips."""
    parts = [box([1.0, 1.0, 0.04], [0, 0, 0.02], (60, 60, 65))]
    for k in range(4):
        parts.append(box([0.80, 0.04, 0.004], [0, -0.3 + k * 0.2, 0.042], (200, 170, 60)))
    return trimesh.util.concatenate(parts)


def jackal_dock():
    """RECONSTRUCTED docking charger: base plate with charge contacts and guide rails."""
    return trimesh.util.concatenate([
        box([0.70, 0.60, 0.02], [0, 0, 0.01], (60, 60, 65)),
        box([0.05, 0.60, 0.25], [-0.33, 0, 0.13], (240, 190, 30)),
        box([0.60, 0.03, 0.06], [0, 0.29, 0.05], (90, 90, 95)),
        box([0.60, 0.03, 0.06], [0, -0.29, 0.05], (90, 90, 95)),
        box([0.02, 0.10, 0.04], [-0.30, 0.08, 0.10], (200, 170, 60)),
        box([0.02, 0.10, 0.04], [-0.30, -0.08, 0.10], (200, 170, 60)),
    ])

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = {
        "jackal.glb": jackal(),
        "x500.glb": x500(),
        "crane_head.glb": crane_head(),
        # IWR6843ISK: ~ 60 x 74 mm EVM board, antennas on the front face (body x = boresight)
        "iwr6843isk.glb": iwr6843isk(),
        "dwm3001cdk.glb": dwm3001cdk(),
        "dl100.glb": dl100(),
        "dl100_reflector.glb": reflector(),
        "afm60.glb": afm60(),
        "mti630r.glb": mti630r(),
        "charging_pad.glb": heisha_pad(),
        "jackal_dock.glb": jackal_dock(),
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
        "crane_head.glb": {"source": "custom fabricated frame (design model) + official Zivid mesh + reconstructed MTi-630R",
                           "status": "DESIGN MODEL of a custom structure (BOM: sensor head frame and enclosure)"},
        "iwr6843isk.glb": {"source": "Texas Instruments design files SWRR164 (xWR6843ISK Rev D), "
                                     "IWR/3D_Step/PROC073D.step, https://www.ti.com/lit/zip/swrr164; tessellated "
                                     "(gmsh) and decimated", "license": "TI design files, provided by TI for use with "
                                     "TI products; attribution retained",
                           "status": "OFFICIAL manufacturer CAD (colours assigned by height: PCB / antennas / parts)"},
        "dwm3001cdk.glb": {"source": "reconstructed from the features in the Qorvo DWM3001CDK product brief "
                                     "(module, 2x micro-USB, 26-pin RPi header, battery connector, buttons, LEDs)",
                           "status": "RECONSTRUCTED - no official CAD published; outline dimensions approximate "
                                     "(not published by Qorvo)"},
        "dl100.glb": {"source": "reconstructed from SICK DL100 datasheet dimensions 69.4 x 82.5 x 100.2 mm "
                                "(https://www.sick.com/media/pdf/9/29/629/dataSheet_DL100-23AB2211_1095772_en.pdf)",
                      "status": "RECONSTRUCTED from published dimensions (SICK CAD not downloaded)"},
        "dl100_reflector.glb": {"source": "reconstructed reflector plate for the DL100", "status": "RECONSTRUCTED"},
        "afm60.glb": {"source": "reconstructed from the SICK AFM60 60 mm servo-flange encoder class",
                      "status": "RECONSTRUCTED - body length approximate"},
        "mti630r.glb": {"source": "reconstructed from Movella MTi-630R dimensions 56.5 x 40.9 x 24.75 mm "
                                  "(https://www.movella.com/mti-630r)", "status": "RECONSTRUCTED from published dimensions"},
        "charging_pad.glb": {"source": "reconstructed HEISHA C500-class contact charging pad", "status": "RECONSTRUCTED"},
        "jackal_dock.glb": {"source": "reconstructed docking charger", "status": "RECONSTRUCTED"},
        "scan_pattern": {"source": "Livox Mid-360 non-repetitive pattern CSV (Livox laser simulation)", "license": "MIT"},
    }
    with open(A / "asset_sources.json", "w") as f:
        json.dump(sources, f, indent=1)


if __name__ == "__main__":
    main()
