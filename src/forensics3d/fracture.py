"""Quebra virtual reprodutível por diagrama de Voronoi 3D anisotrópico.

As sementes são sorteadas na superfície com probabilidade proporcional à área e
inversamente proporcional à espessura local, de modo que regiões finas se
partem mais. A distância usa uma métrica anisotrópica constante; por isso as
fronteiras são planos e o recorte é exato. O modelo é geométrico e não simula a
mecânica da fratura.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from . import Forensics3DError
from .surface import area, closed, signed_volume, triangles


@dataclass
class Fragment:
    mesh: vtk.vtkPolyData
    is_fracture: np.ndarray  # por face
    cell: int

    def areas(self) -> tuple[float, float]:
        """Área externa e área de fratura, em mm²."""
        t = triangles(self.mesh)
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        return float(a[~self.is_fracture].sum()), float(a[self.is_fracture].sum())


def to_polydata(vertices, faces) -> vtk.vtkPolyData:
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(vertices, dtype=float), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.asarray(faces, dtype=np.int64).ravel(), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def sample_surface(mesh, n: int, rng, weights=None):
    """Pontos uniformes por área (ou por peso de face). Devolve pontos, normais, faces e baricêntricas."""
    t = triangles(mesh)
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    p = norm if weights is None else norm * weights
    face = rng.choice(len(t), n, p=p / p.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    bary = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
    return np.einsum("ij,ijk->ik", bary, t[face]), cross[face] / norm[face, None], face, bary


def thickness(mesh, points, normals, limit: float = 50.0) -> np.ndarray:
    """Distância em mm até a face oposta, ao longo da normal para dentro."""
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    out = np.full(len(points), limit)
    t, x, pc, sub, cell = vtk.reference(0.0), [0.0] * 3, [0.0] * 3, vtk.reference(0), vtk.reference(0)
    for i, (p, n) in enumerate(zip(points, normals)):
        start = p - 1e-3 * n
        if locator.IntersectWithLine(start, p - limit * n, 1e-9, t, x, pc, sub, cell):
            out[i] = np.linalg.norm(np.array(x) - p)
    return out


def choose_seeds(mesh, n: int, rng, exponent: float = 1.0) -> np.ndarray:
    pool, normals, _, _ = sample_surface(mesh, max(2000, 50 * n), rng)
    weight = np.maximum(thickness(mesh, pool, normals), 0.5) ** -exponent
    return pool[rng.choice(len(pool), n, replace=False, p=weight / weight.sum())]


def fracture(mesh, pieces: int = 8, seed: int = 1, exponent: float = 1.0, stretch=(1.0, 1.0, 1.0)) -> list[Fragment]:
    """Divide uma malha estanque. O número final de fragmentos pode superar o de sementes,
    pois uma célula pode conter partes desconectadas."""
    if pieces < 2:
        raise Forensics3DError("São necessárias ao menos duas sementes")
    if min(stretch) <= 0:
        raise Forensics3DError("Os fatores de anisotropia devem ser positivos")
    solid_mesh = closed(mesh)
    if solid_mesh is None:
        raise Forensics3DError("A malha não é estanque. Repare com: forensics3d clean --voxel 0.8")
    vertices = vtk_to_numpy(solid_mesh.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(solid_mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    solid = manifold3d.Manifold(manifold3d.Mesh64(vertices, faces.astype(np.uint64)))
    if solid.status() != manifold3d.Error.NoError:
        raise Forensics3DError(f"A malha não define um sólido válido: {solid.status()}")

    seeds = choose_seeds(solid_mesh, pieces, np.random.default_rng(seed), exponent)
    metric = 1 / np.asarray(stretch, float) ** 2
    fragments = []
    for i, s in enumerate(seeds):
        others = np.delete(seeds, i, axis=0)
        # x pertence à célula i se (x-s_i)'M(x-s_i) <= (x-s_j)'M(x-s_j)
        normals = 2 * (s - others) * metric
        offsets = (metric * (s**2 - others**2)).sum(axis=1)
        length = np.linalg.norm(normals, axis=1)
        normals, offsets = normals / length[:, None], offsets / length
        cell = solid
        for k in np.argsort(length):
            cell = cell.trim_by_plane(normals[k].tolist(), float(offsets[k]))
            if cell.is_empty():
                break
        for part in cell.decompose():
            raw = part.to_mesh64()
            v, f = np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts).astype(np.int64)
            if len(f) == 0:
                continue
            on_plane = np.abs(v @ normals.T - offsets) < 1e-6
            candidate = on_plane[f].all(axis=1)
            poly = to_polydata(v, f)
            # A tampa aponta contra a normal do plano de corte.
            t = v[f]
            fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-300)[:, None]
            flag = (candidate & (fn @ normals.T < -0.999)).any(axis=1)
            fragments.append(Fragment(poly, flag, i))
    if not fragments:
        raise Forensics3DError("A quebra não produziu fragmentos")
    volumes = [signed_volume(f.mesh) for f in fragments]
    return [fragments[k] for k in np.argsort(volumes)[::-1]]


def fragmentation_index(volumes) -> float:
    """1 - soma(p_i²), com p_i a fração do volume. Zero para osso íntegro."""
    p = np.asarray(volumes) / np.sum(volumes)
    return float(1 - (p**2).sum())


def report(mesh, fragments) -> dict:
    whole = closed(mesh)
    total, outer = signed_volume(whole), area(whole)
    rows = []
    for k, f in enumerate(fragments, 1):
        external, broken = f.areas()
        rows.append({"id": k, "semente": f.cell + 1, "volume_cm3": signed_volume(f.mesh) / 1000,
                     "area_externa_cm2": external / 100, "area_fratura_cm2": broken / 100})
    volumes = [r["volume_cm3"] for r in rows]
    return {
        "volume_original_cm3": total / 1000,
        "erro_relativo_volume": abs(sum(volumes) * 1000 - total) / total,
        "erro_relativo_area_externa": abs(sum(r["area_externa_cm2"] for r in rows) * 100 - outer) / outer,
        "indice_fragmentacao": fragmentation_index(volumes),
        "fragmentos": rows,
    }


def point_cloud(fragment: Fragment, n: int = 4096, seed: int = 1) -> dict[str, np.ndarray]:
    """Nuvem determinística com posição, normal, curvatura média e marca de fratura."""
    pts, normals, face, bary = sample_surface(fragment.mesh, n, np.random.default_rng(seed))
    curv = vtk.vtkCurvatures()
    curv.SetInputData(fragment.mesh)
    curv.SetCurvatureTypeToMean()
    curv.Update()
    h = vtk_to_numpy(curv.GetOutput().GetPointData().GetScalars())
    faces = vtk_to_numpy(fragment.mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return {"xyz": pts, "normal": normals, "curvatura_media": (h[faces[face]] * bary).sum(axis=1),
            "fratura": fragment.is_fracture[face]}
