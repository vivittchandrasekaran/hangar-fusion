"""Generate simple validation objects (not the challenge object) for regression runs."""
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent.parent / "data" / "test_objects"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. simple box on the floor (crate-like)
    box = trimesh.creation.box([6.0, 3.0, 2.0])
    box.apply_translation([2.0, -4.0, 1.0])
    box.export(OUT / "box_6x3x2.stl")
    # 2. small aircraft-like object: fuselage cylinder + wing slab + fin, rotated and offset
    fus = trimesh.creation.cylinder(radius=1.0, height=12.0, sections=48)
    fus.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    fus.apply_translation([0, 0, 2.2])
    wing = trimesh.creation.box([2.5, 14.0, 0.25])
    wing.apply_translation([0.5, 0, 1.6])
    fin = trimesh.creation.box([1.8, 0.2, 2.5])
    fin.apply_translation([-5.2, 0, 4.2])
    gear = [trimesh.creation.cylinder(radius=0.15, height=1.2) for _ in range(3)]
    for g, p in zip(gear, ([3.5, 0, 0.6], [-0.5, 1.5, 0.6], [-0.5, -1.5, 0.6])):
        g.apply_translation(p)
    plane = trimesh.util.concatenate([fus, wing, fin, *gear])
    plane.apply_transform(trimesh.transformations.rotation_matrix(np.radians(27), [0, 0, 1]))
    plane.apply_translation([-6.0, 8.0, 0.0])
    plane.export(OUT / "small_aircraft_rotated.stl")
    # 3. same geometry under a different file name, for filename-invariance tests
    plane.export(OUT / "zz_unnamed_object_copy.stl")
    for p in sorted(OUT.glob("*.stl")):
        m = trimesh.load(p)
        print(p.name, m.bounds.round(2).tolist(), round(m.area, 1))


if __name__ == "__main__":
    main()
