"""Medidas e operações de malha (SegmentStatistics e SurfaceToolbox)."""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from . import Forensics3DError


def _run(vtk_filter, mesh):
    vtk_filter.SetInputData(mesh)
    vtk_filter.Update()
    return vtk_filter.GetOutput()


def triangles(mesh) -> np.ndarray:
    points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return points[faces]


def signed_volume(mesh) -> float:
    """Volume em mm³ pelo teorema da divergência; exato para malha fechada."""
    t = triangles(mesh)
    t = t - t.reshape(-1, 3).mean(axis=0)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def area(mesh) -> float:
    t = triangles(mesh)
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def open_edges(mesh) -> tuple[int, int]:
    """Número de arestas de borda e de arestas não manifold."""
    counts = []
    for kind in ("Boundary", "NonManifold"):
        edges = vtk.vtkFeatureEdges()
        edges.ExtractAllEdgeTypesOff()
        getattr(edges, f"Set{kind}Edges")(True)
        counts.append(_run(edges, clean(mesh)).GetNumberOfCells())
    return counts[0], counts[1]


def is_closed(mesh) -> bool:
    """Verdadeiro se cada aresta tem o mesmo número de faces nos dois sentidos.

    Aceita arestas compartilhadas por quatro faces, comuns em malhas de
    segmentação, desde que a superfície continue fechada e orientada.
    """
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    n = mesh.GetNumberOfPoints()
    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    return bool(np.array_equal(np.sort(a * n + b), np.sort(b * n + a)))


def closed(mesh):
    """Devolve a malha limpa e orientada se for estanque; caso contrário, None."""
    merged = clean(mesh)
    if not is_closed(merged):
        merged = orient(merged)
        if not is_closed(merged):
            return None
    if signed_volume(merged) < 0:
        reverse = vtk.vtkReverseSense()
        reverse.ReverseCellsOn()
        merged = _run(reverse, merged)
    return merged


def measure(mesh) -> dict:
    """Área e volume. O volume só é informado para malha estanque."""
    merged = clean(mesh)
    boundary, nonmanifold = open_edges(merged)
    solid = closed(merged)
    result = {
        "pontos": merged.GetNumberOfPoints(),
        "faces": merged.GetNumberOfPolys(),
        "estanque": solid is not None,
        "arestas_de_borda": boundary,
        "arestas_nao_manifold": nonmanifold,
        "area_cm2": area(merged) / 100,
        "volume_cm3": None,
        "volume_cm3_metodo_slicer": None,
    }
    if solid is not None:
        result["volume_cm3"] = signed_volume(solid) / 1000
        properties = vtk.vtkMassProperties()
        properties.SetInputData(solid)
        result["volume_cm3_metodo_slicer"] = properties.GetVolume() / 1000
    return result


def clean(mesh):
    """Une pontos coincidentes e descarta células degeneradas."""
    cleaner = vtk.vtkCleanPolyData()
    cleaner.ConvertPolysToLinesOff()
    cleaner.ConvertLinesToPointsOff()
    tri = vtk.vtkTriangleFilter()
    tri.PassLinesOff()
    tri.PassVertsOff()
    return _run(tri, _run(cleaner, mesh))


def orient(mesh):
    normals = vtk.vtkPolyDataNormals()
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    return _run(normals, mesh)


def largest(mesh):
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetExtractionModeToLargestRegion()
    return clean(_run(connectivity, clean(mesh)))


def fill_holes(mesh, size: float = 1000.0):
    holes = vtk.vtkFillHolesFilter()
    holes.SetHoleSize(size)
    return orient(clean(_run(holes, clean(mesh))))


def decimate(mesh, reduction: float):
    if not 0 < reduction < 1:
        raise Forensics3DError("A redução deve ficar entre 0 e 1")
    dec = vtk.vtkDecimatePro()
    dec.SetTargetReduction(reduction)
    dec.PreserveTopologyOn()
    dec.BoundaryVertexDeletionOff()
    return _run(dec, clean(mesh))


def smooth(mesh, iterations: int = 30, pass_band: float = 0.1):
    """Suavização de Taubin, com os valores padrão do SurfaceToolbox."""
    taubin = vtk.vtkWindowedSincPolyDataFilter()
    taubin.SetNumberOfIterations(iterations)
    taubin.SetPassBand(pass_band)
    taubin.BoundarySmoothingOn()
    return _run(taubin, clean(mesh))


def transform_mesh(mesh, transform):
    """Aplica uma transformação VTK e mantém as faces voltadas para fora."""
    tf = vtk.vtkTransformFilter()
    tf.SetTransform(transform)
    out = _run(tf, mesh)
    if isinstance(transform, vtk.vtkLinearTransform) and transform.GetMatrix().Determinant() < 0:
        reverse = vtk.vtkReverseSense()
        reverse.ReverseCellsOn()
        out = _run(reverse, out)
    return out


def mirror(mesh, axis: str = "x", origin=(0.0, 0.0, 0.0)):
    """Espelha pelo plano perpendicular ao eixo, que passa por origin."""
    scale = [1, 1, 1]
    scale["xyz".index(axis)] = -1
    t = vtk.vtkTransform()
    t.Translate(*origin)
    t.Scale(*scale)
    t.Translate(*[-v for v in origin])
    return transform_mesh(mesh, t)
