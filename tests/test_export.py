import numpy as np


def test_ply_roundtrip(tmp_path):
    from autonomy.fusion import read_ply, write_ply
    p = np.random.default_rng(0).normal(size=(1000, 3)).astype(np.float32)
    write_ply(tmp_path / "a.ply", p, np.zeros(1000, np.uint8), np.arange(1000, dtype=np.uint32))
    q = read_ply(tmp_path / "a.ply")
    assert np.allclose(p, q)
    head = (tmp_path / "a.ply").read_bytes()[:400].decode(errors="ignore")
    assert "binary_little_endian" in head and "element vertex 1000" in head


def test_voxel_reduce_merges_close_points():
    from autonomy.fusion import voxel_reduce
    p = np.array([[0.0001, 0.0001, 0.0001], [0.0002, 0.0002, 0.0002], [0.01, 0.01, 0.01]])
    out, = voxel_reduce(p, 0.005)
    assert len(out) == 2


def test_open3d_reads_our_ply(tmp_path):
    import open3d as o3d
    from autonomy.fusion import write_ply
    p = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    write_ply(tmp_path / "b.ply", p, np.ones(500, np.uint8), np.zeros(500, np.uint32))
    pc = o3d.io.read_point_cloud(str(tmp_path / "b.ply"))
    assert len(pc.points) == 500


def test_downsample_keeps_only_original_measured_points(tmp_path):
    """Optimised output must never invent or move points (Rule 7)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from autonomy.fusion import write_ply
    from evaluation.evaluate import read_ply_full
    from scripts.downsample_ply import downsample
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.1, size=(20000, 3)).astype(np.float32)
    s = rng.integers(0, 4, 20000).astype(np.uint8)
    write_ply(tmp_path / "in.ply", p, s, np.arange(20000, dtype=np.uint32))
    n = downsample(tmp_path / "in.ply", tmp_path / "out.ply", 0.01, log=lambda *_: None)
    P, S, C = read_ply_full(tmp_path / "out.ply")
    assert 0 < n < 20000 and len(P) == n
    assert np.array_equal(P.astype(np.float32), p[C]) and np.array_equal(S, s[C])   # exact original records
    vox = np.floor(P / 0.01).astype(int)
    assert len(np.unique(vox, axis=0)) == n                                         # one point per voxel
