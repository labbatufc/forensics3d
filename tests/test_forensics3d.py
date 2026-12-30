import json
import math

import numpy as np
import pytest
import SimpleITK as sitk
import vtk

from forensics3d import Forensics3DError, io, landmarks, segment, surface
from forensics3d.cli import main


def poly(source):
    source.Update()
    return surface.clean(source.GetOutput())


def cube(x=10, y=20, z=30, center=(100, 50, -40)):
    s = vtk.vtkCubeSource()
    s.SetXLength(x), s.SetYLength(y), s.SetZLength(z)
    s.SetCenter(*center)
    return poly(s)


def sphere(r=10, res=100):
    s = vtk.vtkSphereSource()
    s.SetRadius(r), s.SetThetaResolution(res), s.SetPhiResolution(res)
    return poly(s)


def rotation(seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


@pytest.fixture
def pts():
    return np.random.default_rng(1).uniform(-80, 80, (12, 3))


def test_measure_cube_exact():
    m = surface.measure(cube())
    assert m["estanque"]
    assert m["volume_cm3"] == pytest.approx(6.0, rel=1e-6)
    assert m["area_cm2"] == pytest.approx(22.0, rel=1e-6)


def test_measure_sphere():
    m = surface.measure(sphere())
    assert m["volume_cm3"] == pytest.approx(4 / 3 * math.pi, rel=3e-3)
    assert m["volume_cm3_metodo_slicer"] == pytest.approx(m["volume_cm3"], rel=1e-2)


def test_open_mesh_has_no_volume_and_can_be_closed():
    s = vtk.vtkSphereSource()
    s.SetRadius(10), s.SetThetaResolution(60), s.SetPhiResolution(60), s.SetStartPhi(40)
    m = poly(s)
    assert surface.measure(m)["volume_cm3"] is None
    closed = surface.measure(surface.fill_holes(m))
    assert closed["estanque"] and closed["volume_cm3"] > 3.9


@pytest.mark.parametrize("axis", "xyz")
def test_mirror(axis):
    m = cube()
    out = surface.mirror(m, axis, (1, 2, 3))
    assert surface.signed_volume(out) == pytest.approx(surface.signed_volume(m))
    i = "xyz".index(axis)
    assert out.GetCenter()[i] == pytest.approx(2 * (i + 1) - m.GetCenter()[i])
    back = surface.mirror(out, axis, (1, 2, 3))
    assert np.allclose(surface.triangles(back).mean((0, 1)), surface.triangles(m).mean((0, 1)))


def test_largest_and_decimate_and_smooth():
    a = vtk.vtkAppendPolyData()
    a.AddInputData(sphere(10)), a.AddInputData(cube(1, 1, 1))
    a.Update()
    big = surface.largest(a.GetOutput())
    assert surface.measure(big)["volume_cm3"] == pytest.approx(4 / 3 * math.pi, rel=3e-3)
    dec = surface.decimate(big, 0.5)
    assert dec.GetNumberOfPolys() < 0.6 * big.GetNumberOfPolys()
    assert surface.measure(surface.smooth(big))["volume_cm3"] == pytest.approx(4 / 3 * math.pi, rel=2e-2)


def phantom(direction=np.eye(3)):
    """Esfera de raio 12 mm em (5, -3, 8) mais ruído pequeno e isolado."""
    spacing = np.array([0.6, 0.8, 1.0])
    size = np.array([60, 50, 40])
    img = sitk.Image(size.tolist(), sitk.sitkInt16)
    img.SetSpacing(spacing.tolist())
    img.SetDirection(np.asarray(direction).ravel().tolist())
    center = np.array([5.0, -3.0, 8.0])
    img.SetOrigin((center - direction @ (spacing * (size - 1) / 2)).tolist())
    k, j, i = np.mgrid[: size[2], : size[1], : size[0]]
    offset = np.stack([i, j, k], -1) * spacing - spacing * (size - 1) / 2
    data = np.where((offset**2).sum(-1) <= 144, 1000, -1000).astype(np.int16)
    data[0, 0, 0] = 1000
    out = sitk.GetImageFromArray(data)
    out.CopyInformation(img)
    return out


@pytest.mark.parametrize("direction", [np.eye(3), np.diag([-1.0, 1, 1]), rotation(3)], ids=["identidade", "espelhada", "obliqua"])
def test_segment_position_volume_orientation(direction):
    mask = segment.keep_islands(segment.threshold_mask(phantom(direction), 300))
    mesh = segment.mask_to_mesh(mask)
    m = surface.measure(mesh)
    assert m["estanque"]
    assert surface.signed_volume(mesh) > 0
    assert m["volume_cm3"] == pytest.approx(4 / 3 * math.pi * 1.728, rel=0.03)
    assert np.allclose(surface.triangles(mesh).mean((0, 1)), [5, -3, 8], atol=0.2)


def test_object_touching_border_is_closed():
    img = sitk.GetImageFromArray(np.ones((5, 5, 5), np.int16))
    m = surface.measure(segment.mask_to_mesh(segment.threshold_mask(img, 1), smoothing=0))
    assert m["estanque"]


def test_islands_and_kernel():
    mask = segment.threshold_mask(phantom(), 300)
    n = lambda im: int(sitk.GetArrayFromImage(im).sum())
    assert n(segment.keep_islands(mask, 1)) == n(mask) - 1
    assert n(segment.keep_islands(mask, 5)) == n(mask)
    assert n(segment.keep_islands(mask, 5, min_mm3=1)) == n(mask) - 1
    assert segment.kernel_pixels(3, (1, 1, 1)) == [3, 3, 3]
    assert n(segment.median(mask, 3)) < n(mask)


@pytest.mark.parametrize("kind", landmarks.KINDS)
def test_registration_recovers_known_transform(pts, kind):
    r = np.eye(3) if kind == "translation" else rotation(5)
    s = 1.3 if kind in ("similarity", "affine", "tps") else 1.0
    fixed = s * pts @ r.T + [10, -20, 30]
    t = landmarks.fit(fixed, pts, kind)
    probe = np.array([[1.0, 2, 3], [-40, 50, 60]])
    assert np.allclose(landmarks.transform_points(t, probe), s * probe @ r.T + [10, -20, 30], atol=1e-3)
    assert landmarks.leave_one_out(fixed, pts, kind).max() < 1e-2


def test_rigid_does_not_scale(pts):
    t = landmarks.fit(pts * 1.5, pts, "rigid")
    assert t.GetMatrix().Determinant() == pytest.approx(1)


def test_transform_file_matches_itk_direction(pts, tmp_path):
    fixed = pts @ rotation(5).T + [1, 2, 3]
    landmarks.save_transform(fixed, pts, "rigid", tmp_path / "t.tfm")
    itk = sitk.ReadTransform(str(tmp_path / "t.tfm"))
    assert np.allclose(itk.TransformPoint(fixed[0].tolist()), pts[0], atol=1e-6)
    t = landmarks.load_transform(tmp_path / "t.tfm")
    assert np.allclose(landmarks.transform_points(t, pts), fixed, atol=1e-6)


def test_bad_landmarks(pts):
    line = np.outer(np.arange(5.0), [1, 2, 3])
    with pytest.raises(Forensics3DError):
        landmarks.fit(line, line, "rigid")
    flat = pts * [1, 1, 0]
    for kind in ("affine", "tps"):
        with pytest.raises(Forensics3DError):
            landmarks.fit(flat, flat, kind)
    with pytest.raises(Forensics3DError):
        landmarks.pair([("a", pts[0]), ("a", pts[1])], [("a", pts[0])])


def test_pairs_by_label_ignore_missing(pts):
    fixed = [(str(i), p) for i, p in enumerate(pts)]
    labels, f, m = landmarks.pair(fixed, fixed[:1:-1])
    assert labels == [str(i) for i in range(2, 12)] and np.array_equal(f, m)


def test_landmark_formats(tmp_path):
    io.write_landmarks([("násio", np.array([1.5, 2, 3]))], tmp_path / "a.mrk.json")
    io.write_landmarks([("násio", np.array([1.5, 2, 3]))], tmp_path / "a.csv")
    (tmp_path / "a.fcsv").write_text(
        "# Markups fiducial file version = 4.6\n# CoordinateSystem = 0\n"
        "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n"
        "1,-1.5,-2,3,0,0,0,1,1,1,0,násio,,\n", encoding="utf-8")
    for name in ("a.mrk.json", "a.csv", "a.fcsv"):
        ((label, p),) = io.read_landmarks(tmp_path / name)
        assert label == "násio" and np.allclose(p, [1.5, 2, 3])
    doc = json.loads((tmp_path / "a.mrk.json").read_text(encoding="utf-8"))
    doc["markups"][0]["controlPoints"][0]["positionStatus"] = "undefined"
    (tmp_path / "b.mrk.json").write_text(json.dumps(doc))
    with pytest.raises(Forensics3DError):
        io.read_landmarks(tmp_path / "b.mrk.json")


def test_curves():
    a = np.radians(np.linspace(0, 90, 7))
    arc = 10 * np.column_stack([np.cos(a), np.sin(a), 0 * a])
    true = 5 * math.pi
    assert landmarks.curve_length(arc) < true
    assert landmarks.curve_length(arc, "spline") == pytest.approx(true, rel=5e-3)
    s = sphere(10, 200)
    assert landmarks.curve_length(arc[[0, -1]], "surface", s) == pytest.approx(true, rel=0.03)
    two = vtk.vtkAppendPolyData()
    two.AddInputData(s), two.AddInputData(cube())
    two.Update()
    with pytest.raises(Forensics3DError):
        landmarks.curve_length(np.array([[10, 0, 0], [105, 60, -25.0]]), "surface", two.GetOutput())


def test_cli_end_to_end(tmp_path, capsys):
    d = lambda n: str(tmp_path / n)
    run = lambda *a: (main(list(a)), capsys.readouterr())
    sitk.WriteImage(phantom(), d("ct.nrrd"))
    code, out = run("segment", d("ct.nrrd"), "--lower", "300", "-o", d("bone.stl"))
    assert code == 0
    res = json.loads(out.out)
    assert res["volume_cm3"] == pytest.approx(res["volume_cm3_voxels"], rel=0.02)
    p = np.random.default_rng(0).uniform(-10, 10, (6, 3))
    io.write_landmarks([(f"L{i}", v) for i, v in enumerate(p)], d("m.mrk.json"))
    io.write_landmarks([(f"L{i}", v + [50, 0, 0]) for i, v in enumerate(p)], d("f.mrk.json"))
    for kind, name in (("rigid", "t.tfm"), ("tps", "t.json")):
        code, out = run("register", "--fixed", d("f.mrk.json"), "--moving", d("m.mrk.json"), "--type", kind, "-o", d(name))
        assert code == 0 and json.loads(out.out)["rms_ajuste_mm"] < 1e-4
        assert run("apply", d(name), d("bone.stl"), "-o", d("moved.stl"))[0] == 0
        assert np.allclose(surface.triangles(io.read_mesh(d("moved.stl"))).mean((0, 1)), [55, -3, 8], atol=0.2)
    for cmd in (["measure", d("bone.stl"), d("moved.stl")], ["mirror", d("bone.stl"), "-o", d("x.ply")],
                ["clean", d("bone.stl"), "--largest", "--decimate", "0.5", "--fill-holes", "100", "-o", d("c.obj")],
                ["curve", d("m.mrk.json"), "--mode", "spline"]):
        assert run(*cmd)[0] == 0, cmd
    code, out = run("measure", d("nada.stl"))
    assert code == 1 and "não encontrado" in out.err and out.out == ""


def test_dicom_series(tmp_path):
    img = phantom()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for k in range(img.GetDepth()):
        s = img[:, :, k]
        o = img.TransformIndexToPhysicalPoint((0, 0, k))
        for tag, v in {"0008|0060": "CT", "0020|000e": "1.2.3.4", "0020|000d": "1.2.3", "0008|0018": f"1.2.3.4.{k + 1}",
                       "0020|0032": "\\".join(map(str, o)), "0020|0037": "1\\0\\0\\0\\1\\0", "0020|0013": str(k),
                       "0018|0050": "1.0"}.items():
            s.SetMetaData(tag, v)
        writer.SetFileName(str(tmp_path / f"{99 - k}.dcm"))
        writer.Execute(s)
    back = io.read_volume(tmp_path)
    assert np.allclose(back.GetOrigin(), img.GetOrigin(), atol=1e-3)
    assert np.array_equal(sitk.GetArrayFromImage(back), sitk.GetArrayFromImage(img))
