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
