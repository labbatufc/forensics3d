"""Registro por landmarks (FiducialRegistration e Thin-Plate Spline) e comprimento de curvas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk

from . import Forensics3DError
from .io import _output, _require

LINEAR = {
    "translation": (sitk.VersorRigid3DTransform, 1),
    "rigid": (sitk.VersorRigid3DTransform, 3),
    "similarity": (sitk.Similarity3DTransform, 3),
    "affine": (sitk.AffineTransform, 4),
}
KINDS = [*LINEAR, "tps"]


def pair(fixed, moving, by: str = "label"):
    """Forma pares por nome (só os presentes nas duas listas) ou por ordem."""
    if by == "order":
        if len(fixed) != len(moving):
            raise Forensics3DError(f"As listas têm tamanhos diferentes: {len(fixed)} e {len(moving)}")
        labels = [label for label, _ in fixed]
        return labels, np.array([p for _, p in fixed]), np.array([p for _, p in moving])
    maps = []
    for name, points in (("fixa", fixed), ("móvel", moving)):
        labels = [label for label, _ in points]
        if "" in labels or len(set(labels)) != len(labels):
            raise Forensics3DError(f"A lista {name} tem nomes vazios ou repetidos. Corrija ou use --match order")
        maps.append(dict(points))
    common = [label for label, _ in fixed if label in maps[1]]
    if not common:
        raise Forensics3DError("As listas não têm landmarks com o mesmo nome")
    return common, np.array([maps[0][c] for c in common]), np.array([maps[1][c] for c in common])


def _check(points: np.ndarray, kind: str) -> None:
    needed = 4 if kind == "tps" else LINEAR[kind][1]
    if len(points) < needed:
        raise Forensics3DError(f"O registro {kind} exige ao menos {needed} pares; há {len(points)}")
    if needed == 1:
        return
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    rank = int((singular > 1e-6 * max(singular[0], 1e-12)).sum())
    if rank < (3 if needed == 4 else 2):
        raise Forensics3DError("Os landmarks são coplanares ou colineares e não definem esse registro")


def fit(fixed: np.ndarray, moving: np.ndarray, kind: str):
    """Devolve a transformação VTK que leva os pontos móveis ao espaço fixo."""
    _check(fixed, kind)
    _check(moving, kind)
    if kind == "tps":
        tps = vtk.vtkThinPlateSplineTransform()
        tps.SetBasisToR()
        tps.SetSourceLandmarks(_points(moving))
        tps.SetTargetLandmarks(_points(fixed))
        tps.Update()
        return tps
    itk = fit_itk(fixed, moving, kind)
    return _to_vtk(itk)


def fit_itk(fixed, moving, kind) -> sitk.AffineTransform:
    """Transformação ITK do espaço fixo para o móvel, como o módulo FiducialRegistration grava."""
    out = sitk.AffineTransform(3)
    if kind == "translation":
        out.SetTranslation((moving.mean(axis=0) - fixed.mean(axis=0)).tolist())
        return out
    cls = LINEAR[kind][0]
    base = cls(3) if kind == "affine" else cls()
    result = sitk.LandmarkBasedTransformInitializer(base, fixed.ravel().tolist(), moving.ravel().tolist())
    result = cls(result)
    out.SetCenter(result.GetCenter())
    out.SetMatrix(result.GetMatrix())
    out.SetTranslation(result.GetTranslation())
    return out


def _to_vtk(itk: sitk.Transform) -> vtk.vtkTransform:
    offset = np.array(itk.TransformPoint((0.0, 0.0, 0.0)))
    m = np.eye(4)
    for c in range(3):
        m[:3, c] = np.array(itk.TransformPoint(np.eye(3)[c].tolist())) - offset
    m[:3, 3] = offset
    if abs(np.linalg.det(m)) < 1e-12:
        raise Forensics3DError("A transformação não tem inversa")
    t = vtk.vtkTransform()
    t.SetMatrix(np.linalg.inv(m).ravel().tolist())
    return t


def _points(array) -> vtk.vtkPoints:
    pts = vtk.vtkPoints()
    pts.SetDataTypeToDouble()
    for p in array:
        pts.InsertNextPoint(*map(float, p))
    return pts


def transform_points(transform, points) -> np.ndarray:
    return np.array([transform.TransformDoublePoint(*map(float, p)) for p in points])


def rms(a, b) -> float:
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(axis=1).mean()))


def leave_one_out(fixed, moving, kind) -> np.ndarray | None:
    """Erro em cada landmark quando ele não participa do ajuste."""
    errors = []
    for i in range(len(fixed)):
        keep = np.arange(len(fixed)) != i
        try:
            t = fit(fixed[keep], moving[keep], kind)
        except Forensics3DError:
            return None
        errors.append(np.linalg.norm(transform_points(t, moving[i : i + 1])[0] - fixed[i]))
    return np.array(errors)


def save_transform(fixed, moving, kind, path) -> None:
    """Grava .tfm (linear, abre no Slicer) ou .json (tps)."""
    path = _output(path)
    if kind == "tps":
        if path.suffix.lower() != ".json":
            raise Forensics3DError("Grave a transformação tps em .json")
        doc = {"tipo": "tps", "sistema": "LPS", "movel": moving.tolist(), "fixo": fixed.tolist()}
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    else:
        if path.suffix.lower() not in (".tfm", ".txt"):
            raise Forensics3DError("Grave a transformação linear em .tfm")
        sitk.WriteTransform(fit_itk(fixed, moving, kind), str(path))


def load_transform(path):
    path = _require(path)
    if path.suffix.lower() == ".json":
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            return fit(np.array(doc["fixo"], float), np.array(doc["movel"], float), "tps")
        except (KeyError, ValueError, TypeError) as error:
            raise Forensics3DError(f"Transformação inválida: {path}") from error
    try:
        itk = sitk.ReadTransform(str(path))
    except RuntimeError as error:
        raise Forensics3DError(f"Transformação inválida: {path}") from error
    if not itk.IsLinear():
        raise Forensics3DError("Só transformações lineares são aceitas em .tfm")
    return _to_vtk(itk)


def curve_length(points: np.ndarray, mode: str = "linear", surface=None) -> float:
    """Comprimento em mm: retas, spline cardinal ou caminho pelas arestas da malha."""
    if len(points) < 2:
        raise Forensics3DError("Uma curva exige ao menos dois pontos")
    if mode == "linear":
        path = points
    elif mode == "spline":
        spline = vtk.vtkParametricSpline()
        spline.SetPoints(_points(points))
        path = []
        for u in np.linspace(0, 1, 200 * (len(points) - 1) + 1):
            p = [0.0] * 3
            spline.Evaluate([u, 0, 0], p, [0.0] * 9)
            path.append(p)
        path = np.array(path)
    elif mode == "surface":
        if surface is None:
            raise Forensics3DError("O modo surface exige --mesh")
        locator = vtk.vtkPointLocator()
        locator.SetDataSet(surface)
        locator.BuildLocator()
        ids = [locator.FindClosestPoint(p) for p in points]
        total = 0.0
        for a, b in zip(ids, ids[1:]):
            if a == b:
                continue
            geodesic = vtk.vtkDijkstraGraphGeodesicPath()
            geodesic.SetInputData(surface)
            geodesic.SetStartVertex(a)
            geodesic.SetEndVertex(b)
            geodesic.StopWhenEndReachedOn()
            geodesic.Update()
            out = geodesic.GetOutput()
            nodes = np.array([out.GetPoint(i) for i in range(out.GetNumberOfPoints())])
            ends = {tuple(surface.GetPoint(a)), tuple(surface.GetPoint(b))}
            if len(nodes) < 2 or {tuple(nodes[0]), tuple(nodes[-1])} != ends:
                raise Forensics3DError("Os pontos estão em partes desconectadas da malha")
            total += float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum())
        return total
    else:
        raise Forensics3DError(f"Modo não aceito: {mode}")
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
