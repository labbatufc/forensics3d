"""Misturas sintéticas com número conhecido de indivíduos, para avaliar o MNI."""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from .fracture import fracture, sample_surface, to_polydata
from .landmarks import _points
from .surface import clean, signed_volume


def spread_landmarks(mesh, n: int = 80, seed: int = 1) -> dict[str, np.ndarray]:
    """Pontos bem distribuídos na superfície. São marcas artificiais, não anatômicas."""
    pts, _, _, _ = sample_surface(mesh, 20000, np.random.default_rng(seed))
    chosen = [0]
    d = np.linalg.norm(pts - pts[0], axis=1)
    while len(chosen) < n:
        chosen.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(pts - pts[chosen[-1]], axis=1))
    return {f"S{i + 1:03d}": pts[k] for i, k in enumerate(chosen)}


def virtual_individual(mesh, landmarks, rng, size_sd: float = 0.04, shape_sd: float = 3.0):
    """Varia tamanho e forma do crânio de modo suave. shape_sd em mm por eixo, em 27 pontos de controle."""
    v = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    grid = np.stack(np.meshgrid(*[np.linspace(a, b, 3) for a, b in zip(lo, hi)]), -1).reshape(-1, 3)
    center = (lo + hi) / 2
    scale = float(np.exp(rng.normal(0, size_sd)))
    moved = center + scale * (grid - center) + rng.normal(0, shape_sd, grid.shape)
    tps = vtk.vtkThinPlateSplineTransform()
    tps.SetBasisToR()
    tps.SetSourceLandmarks(_points(grid))
    tps.SetTargetLandmarks(_points(moved))
    out = vtk.vtkPoints()
    tps.TransformPoints(_points(v), out)
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    new = to_polydata(vtk_to_numpy(out.GetData()), faces)
    lm = {k: np.array(tps.TransformDoublePoint(*map(float, p))) for k, p in landmarks.items()}
    return new, lm


def random_pose(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q)), rng.uniform(-300, 300, 3)


def make_mixture(mesh, landmarks, individuals: int, pieces: int = 10, survival: float = 0.6, seed: int = 1,
                 landmark_noise: float = 1.0, min_cm3: float = 1.0, size_sd: float = 0.04, shape_sd: float = 3.0):
    """Devolve lista de (nome, malha, landmarks, indivíduo), em ordem e pose aleatórias."""
    rng = np.random.default_rng(seed)
    bodies = (virtual_individual(mesh, landmarks, rng, size_sd, shape_sd) for _ in range(individuals))
    return mix_bodies(bodies, rng, pieces, survival, landmark_noise, min_cm3)


def mix_bodies(bodies, rng, pieces: int = 10, survival: float = 0.6, landmark_noise: float = 1.0, min_cm3: float = 1.0):
    """Quebra e mistura crânios. bodies é uma sequência de (malha, landmarks), um item por indivíduo."""
    out = []
    for person, (body, lm) in enumerate(bodies):
        parts = [f for f in fracture(body, pieces, int(rng.integers(2**31))) if signed_volume(f.mesh) >= min_cm3 * 1000]
        kept = [f for f in parts if rng.random() < survival] or [parts[int(rng.integers(len(parts)))]]
        for f in kept:
            locator = vtk.vtkStaticCellLocator()
            locator.SetDataSet(f.mesh)
            locator.BuildLocator()
            r, t = random_pose(rng)
            present = {}
            for k, p in lm.items():
                closest, cell, sub, d2 = [0.0] * 3, vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
                locator.FindClosestPoint(p.tolist(), closest, cell, sub, d2)
                if float(d2) < 0.01 and not f.is_fracture[int(cell)]:
                    present[k] = (p + rng.normal(0, landmark_noise, 3)) @ r.T + t
            v = vtk_to_numpy(f.mesh.GetPoints().GetData()) @ r.T + t
            faces = vtk_to_numpy(f.mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
            out.append((to_polydata(v, faces), present, person))
    order = rng.permutation(len(out))
    return [(f"frag_{n + 1:03d}", *out[k]) for n, k in enumerate(order)]


def light(mesh, faces: int = 40000):
    """Versão reduzida e ainda estanque, para simulações rápidas."""
    from .surface import closed, decimate

    m = clean(mesh)
    if m.GetNumberOfPolys() > faces:
        small = decimate(m, 1 - faces / m.GetNumberOfPolys())
        if closed(small) is not None:
            return closed(small)
    return m
