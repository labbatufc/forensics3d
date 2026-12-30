import json

import manifold3d as mf
import numpy as np
import pytest

from forensics3d import Forensics3DError, fracture, mixture, mni
from forensics3d.cli import main
from forensics3d.io import write_landmarks, write_mesh
from test_forensics3d import rotation


@pytest.fixture(scope="module")
def skull():
    """Casca elipsoidal irregular, no tamanho aproximado de um crânio."""
    s = mf.Manifold.sphere(1, 48)
    body = s.scale([70, 90, 65]) + s.scale([30, 25, 40]).translate([0, 75, -45]) + s.scale([15, 20, 12]).translate([62, 20, -30]) + s.scale([15, 20, 12]).translate([-62, 20, -30])
    raw = (body - s.scale([64, 84, 59])).to_mesh64()
    mesh = mixture.clean(fracture.to_polydata(raw.vert_properties[:, :3], raw.tri_verts))
    return mesh, mixture.spread_landmarks(mesh)


def test_graph():
    path = np.zeros((5, 5), bool)
    for i in range(5):
        path[i, (i + 1) % 5] = path[(i + 1) % 5, i] = True
    r = mni.mni(path)  # ciclo ímpar: clique 2, mas exige 3 grupos
    assert r["mni"] == 2 and r["limite_superior"] == 3 and not r["exato"]
    assert mni.mni(np.zeros((4, 4), bool))["mni"] == 1
    assert mni.mni(~np.eye(4, dtype=bool))["mni"] == 4
    assert mni.mni(np.zeros((0, 0), bool))["mni"] == 0
    g = np.random.default_rng(0).random((25, 25)) < 0.4
    g = (g | g.T) & ~np.eye(25, dtype=bool)
    r = mni.mni(g)
    c = np.array(r["grupos"])
    assert not g[c[:, None] == c[None]].any()
    e = r["evidencia"]
    assert g[np.ix_(e, e)].sum() == len(e) * (len(e) - 1)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_mixture_count(skull, n):
    mesh, lm = skull
    ref = mni.Reference(mesh, lm)
    items = mixture.make_mixture(mesh, lm, n, 6, 1.0, seed=n)
    placed, _, conflicts = mni.analyse(ref, [(a, b, c) for a, b, c, _ in items])
    assert mni.mni(conflicts)["mni"] == n


def test_placement_recovers_position(skull):
    mesh, lm = skull
    ref = mni.Reference(mesh, lm)
    r = rotation(2)
    from forensics3d.surface import triangles
    moved = fracture.to_polydata(triangles(mesh).reshape(-1, 3) @ r.T + 50, np.arange(3 * mesh.GetNumberOfPolys()).reshape(-1, 3))
    p = mni.place(ref, "x", moved, {k: v @ r.T + 50 for k, v in lm.items()})
    assert p.scale == pytest.approx(1, abs=0.01)
    assert p.cover.mean() > 0.98


def test_uncertain_position_is_refused(skull):
    mesh, lm = skull
    ref = mni.Reference(mesh, lm)
    first = next(iter(lm.values()))
    near = dict(sorted(lm.items(), key=lambda kv: np.linalg.norm(kv[1] - first))[:3])
    with pytest.raises(Forensics3DError, match="posição incerta"):
        mni.place(ref, "x", mesh, near)


def test_mixture_reproducible(skull):
    a, b = (mixture.make_mixture(*skull, 2, 5, 0.6, 3) for _ in range(2))
    assert [x[3] for x in a] == [x[3] for x in b]
    from forensics3d.surface import triangles
    assert all(np.array_equal(triangles(x[1]), triangles(y[1])) for x, y in zip(a, b))


def test_cli_mni(skull, tmp_path, capsys):
    write_mesh(skull[0], tmp_path / "s.ply")
    d = tmp_path / "mix"
    assert main(["mixture", str(tmp_path / "s.ply"), "-o", str(d), "--individuals", "2", "--pieces", "6", "--survival", "1"]) == 0
    (next(iter((d / "fragmentos").glob("*.mrk.json")))).unlink()
    capsys.readouterr()
    assert main(["mni", str(d / "referencia.ply"), str(d / "referencia.mrk.json"), str(d / "fragmentos"), "--mirror", "-o", str(tmp_path / "r.json")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["mni"] == 2 and "sem arquivo de landmarks" in r["nao_posicionados"].values()
    assert r == json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))


def test_no_fragment_placed(skull, tmp_path, capsys):
    mesh, lm = skull
    ref = mni.Reference(mesh, lm)
    placed, skipped, conflicts = mni.analyse(ref, [("x", mesh, {})])
    assert placed == [] and len(skipped) == 1 and conflicts.shape == (0, 0)
    write_mesh(mesh, tmp_path / "r.ply")
    write_landmarks(list(lm.items()), tmp_path / "r.mrk.json")
    (tmp_path / "f").mkdir()
    write_mesh(mesh, tmp_path / "f" / "a.ply")
    assert main(["mni", str(tmp_path / "r.ply"), str(tmp_path / "r.mrk.json"), str(tmp_path / "f")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["mni"] == 1 and list(r["nao_posicionados"]) == ["a"]
