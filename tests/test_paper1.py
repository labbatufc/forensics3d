import json

import numpy as np
import pytest

from forensics3d import Forensics3DError, fracture, io, reconstruct, surface
from forensics3d.cli import main
from test_forensics3d import cube, rotation, sphere


def shell(outer=30, inner=27):
    import manifold3d as m
    s = m.Manifold.sphere(outer, 96) - m.Manifold.sphere(inner, 96)
    raw = s.to_mesh64()
    return fracture.to_polydata(raw.vert_properties[:, :3], raw.tri_verts)


@pytest.mark.parametrize("stretch", [(1, 1, 1), (3, 1, 1)])
@pytest.mark.parametrize("mesh", [cube(), shell()], ids=["cubo", "casca"])
def test_fracture_conserves(mesh, stretch):
    parts = fracture.fracture(mesh, 9, 1, stretch=stretch)
    r = fracture.report(mesh, parts)
    assert r["erro_relativo_volume"] < 1e-9
    assert r["erro_relativo_area_externa"] < 1e-6
    assert len({p.cell for p in parts}) == 9
    assert all(surface.is_closed(surface.clean(p.mesh)) for p in parts if surface.signed_volume(p.mesh) > 1)


def test_fracture_is_reproducible_and_seed_matters():
    a, b, c = (fracture.fracture(shell(), 6, s) for s in (1, 1, 2))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert np.array_equal(surface.triangles(x.mesh), surface.triangles(y.mesh))
        px, py = fracture.point_cloud(x, 200), fracture.point_cloud(y, 200)
        assert all(np.array_equal(px[k], py[k]) for k in px)
    assert surface.signed_volume(a[0].mesh) != surface.signed_volume(c[0].mesh)


def test_two_piece_fracture_area_matches_between_sides():
    parts = fracture.fracture(cube(), 2, 3)
    assert len(parts) == 2
    assert parts[0].areas()[1] == pytest.approx(parts[1].areas()[1], rel=1e-9)
    assert parts[0].areas()[1] > 0


def test_thickness_and_seed_weighting():
    m = shell()
    p, n, _, _ = fracture.sample_surface(m, 300, np.random.default_rng(0))
    out = np.linalg.norm(p, axis=1) > 28.5
    assert np.median(fracture.thickness(m, p, n)[out]) == pytest.approx(3, abs=0.1)
    # Placa com metade fina (1 mm) e metade grossa (10 mm).
    import manifold3d as mf
    s = mf.Manifold.cube([50, 40, 1]) + mf.Manifold.cube([50, 40, 10]).translate([50, 0, 0])
    raw = s.to_mesh64()
    plate = fracture.to_polydata(raw.vert_properties[:, :3], raw.tri_verts)
    share = lambda e: (fracture.choose_seeds(plate, 200, np.random.default_rng(1), e)[:, 0] < 50).mean()
    assert share(1.0) > share(0.0) + 0.2


def test_fracture_rejects_open_mesh():
    import vtk
    s = vtk.vtkPlaneSource()
    s.Update()
    with pytest.raises(Forensics3DError):
        fracture.fracture(s.GetOutput())


def test_index():
    assert fracture.fragmentation_index([5]) == 0
    assert fracture.fragmentation_index([1, 1, 1, 1]) == pytest.approx(0.75)


def test_align_is_proper_rotation():
    x = np.random.default_rng(0).normal(size=(6, 3))
    r0 = rotation(4)
    s, r, t = reconstruct.align(x, 2 * x @ r0.T + 5, scaling=True)
    assert s == pytest.approx(2) and np.allclose(r, r0) and np.allclose(t, 5)
    _, r, _ = reconstruct.align(x, x * [-1, 1, 1])
    assert np.linalg.det(r) == pytest.approx(1)


LABELS = [f"P{i}" for i in range(12)]
MIRROR = reconstruct.mirror_index(LABELS, [(f"P{i}", f"P{i + 1}") for i in range(4, 12, 2)])


def population(n, seed=0, noise=0.5):
    """Formas simétricas em média, com três modos conhecidos e pose arbitrária."""
    g = np.random.default_rng(99)
    base = g.uniform(-50, 50, (12, 3))
    base[:4, 0] = 0
    base[5::2] = base[4::2] * [-1, 1, 1]
    modes = g.normal(size=(3, 12, 3)) * 3
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        c = base + np.tensordot(r.normal(size=3), modes, 1) + r.normal(size=(12, 3)) * noise
        out.append(c @ rotation(seed * 1000 + k).T + r.uniform(-100, 100, 3))
    return np.array(out)


def test_reconstruction_beats_mean_and_interval_covers():
    atlas = reconstruct.calibrated_atlas(population(80), LABELS, MIRROR)
    rng = np.random.default_rng(5)
    err, base, inside = [], [], []
    for c in population(100, seed=7):
        gone = rng.choice(12, 4, replace=False)
        x = c.copy()
        x[gone] = np.nan
        est, cov = reconstruct.reconstruct(atlas, x)
        assert np.array_equal(np.delete(est, gone, 0), np.delete(c, gone, 0))
        err.append(np.linalg.norm(est - c, axis=1)[gone].mean())
        base.append(np.linalg.norm(reconstruct.reconstruct(atlas, x, "media")[0] - c, axis=1)[gone].mean())
        inside += [(est[j] - c[j]) @ np.linalg.solve(cov[j], est[j] - c[j]) <= reconstruct.CHI2_3_95 for j in gone]
    assert np.mean(err) < 0.7 * np.mean(base)
    assert 0.9 < np.mean(inside) <= 1


def test_estimate_does_not_depend_on_pose():
    atlas = reconstruct.build_atlas(population(40), LABELS, MIRROR)
    x = population(1, seed=3)[0]
    x[:5] = np.nan
    a, ca = reconstruct.reconstruct(atlas, x)
    r = rotation(8)
    b, cb = reconstruct.reconstruct(atlas, x @ r.T + [500, 0, -90])
    assert np.allclose(a @ r.T + [500, 0, -90], b, atol=1e-2)
    assert np.allclose(r @ ca[0] @ r.T, cb[0], rtol=1e-2, atol=1e-2)


def test_reconstruct_needs_four_points():
    atlas = reconstruct.build_atlas(population(10), LABELS, MIRROR)
    x = population(1)[0]
    x[3:] = np.nan
    with pytest.raises(Forensics3DError):
        reconstruct.reconstruct(atlas, x)


def test_cli_paper1(tmp_path, capsys):
    io.write_mesh(shell(), tmp_path / "s.ply")
    out = tmp_path / "frag"
    assert main(["fracture", str(tmp_path / "s.ply"), "-o", str(out), "--points", "128"]) == 0
    r = json.loads((out / "relatorio.json").read_text(encoding="utf-8"))
    assert len(list(out.glob("*.ply"))) == len(list(out.glob("*.npz"))) == len(r["fragmentos"]) >= 8
    assert main(["fracture", str(tmp_path / "s.ply"), "-o", str(out)]) == 1
    assert main(["clean", str(tmp_path / "s.ply"), "--voxel", "1", "-o", str(tmp_path / "v.ply")]) == 0
    train = tmp_path / "treino"
    train.mkdir()
    for i, c in enumerate(population(20)):
        io.write_landmarks(list(zip(LABELS, c)), train / f"{i}.csv")
    (tmp_path / "pares.csv").write_text("\n".join(f"P{i},P{i + 1}" for i in range(4, 12, 2)))
    pairs = ["--pairs", str(tmp_path / "pares.csv")]
    assert main(["atlas", str(train), *pairs, "-o", str(tmp_path / "a.json")]) == 0
    io.write_landmarks(list(zip(LABELS, population(1, 4)[0]))[:8], tmp_path / "f.mrk.json")
    capsys.readouterr()
    assert main(["reconstruct", str(tmp_path / "a.json"), str(tmp_path / "f.mrk.json"), "-o", str(tmp_path / "r.mrk.json"),
                 "--distances", str(tmp_path / "d.csv")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert set(r["estimados"]) == set(LABELS[8:])
    assert len(io.read_landmarks(tmp_path / "r.mrk.json")) == 12
    assert main(["evaluate", str(train), *pairs, "--repeats", "1", "--hidden", "0.4"]) == 0


def test_atlas_without_pairs_is_not_mirrored():
    rng = np.random.default_rng(4)
    base = rng.normal(0, 40, (12, 3))
    configs = base + rng.normal(0, 1, (12, 12, 3))
    labels = [str(i) for i in range(12)]
    atlas = reconstruct.build_atlas(configs, labels)
    _, r, t = reconstruct.align(atlas.mean, base)
    assert np.linalg.norm(atlas.mean @ r.T + t - base, axis=1).max() < 2
