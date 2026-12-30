"""Da tomografia à malha (efeitos Threshold, Islands e Smoothing do Segment Editor)."""

from __future__ import annotations

import SimpleITK as sitk
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from . import Forensics3DError
from .surface import decimate, signed_volume, transform_mesh


def kernel_pixels(size_mm: float, spacing) -> list[int]:
    """Tamanho em voxels, arredondado para ímpar como no Segment Editor."""
    return [max(1, int(round((size_mm / s + 1) / 2) * 2 - 1)) for s in spacing]


def threshold_mask(image: sitk.Image, lower: float, upper: float | None = None) -> sitk.Image:
    values = sitk.GetArrayViewFromImage(image)
    keep = values >= lower
    if upper is not None:
        keep &= values <= upper
    mask = sitk.GetImageFromArray(keep.astype(np.uint8))
    mask.CopyInformation(image)
    return mask


def keep_islands(mask: sitk.Image, count: int = 1, min_mm3: float = 0) -> sitk.Image:
    """Mantém as maiores ilhas, com vizinhança por face."""
    labels = sitk.RelabelComponent(sitk.ConnectedComponent(mask, False), sortByObjectSize=True)
    if min_mm3 > 0:
        voxel = float(np.prod(mask.GetSpacing()))
        labels = sitk.RelabelComponent(labels, minimumObjectSize=int(np.ceil(min_mm3 / voxel)))
    return sitk.Cast((labels >= 1) & (labels <= count), sitk.sitkUInt8)


def median(mask: sitk.Image, size_mm: float) -> sitk.Image:
    radius = [k // 2 for k in kernel_pixels(size_mm, mask.GetSpacing())]
    return sitk.BinaryMedian(mask, radius)


def mask_to_mesh(mask: sitk.Image, smoothing: float = 0.5, decimation: float = 0.0) -> vtk.vtkPolyData:
    """Superfície fechada com os parâmetros de conversão do Slicer (Flying Edges e seno janelado)."""
    if not 0 <= smoothing <= 1:
        raise Forensics3DError("A suavização deve ficar entre 0 e 1")
    array = np.pad(sitk.GetArrayFromImage(mask), 1)
    if not array.any():
        raise Forensics3DError("A máscara está vazia. Revise o limiar")
    grid = vtk.vtkImageData()
    grid.SetDimensions(*array.shape[::-1])
    grid.SetOrigin(-1, -1, -1)
    grid.GetPointData().SetScalars(numpy_to_vtk(array.ravel(), deep=True))
    edges = vtk.vtkDiscreteFlyingEdges3D()
    edges.SetInputData(grid)
    edges.ComputeGradientsOff()
    edges.ComputeNormalsOff()
    edges.SetValue(0, 1)
    edges.Update()
    mesh = edges.GetOutput()
    if decimation > 0:
        mesh = decimate(mesh, decimation)
    if smoothing > 0:
        sinc = vtk.vtkWindowedSincPolyDataFilter()
        sinc.SetInputData(mesh)
        sinc.SetNumberOfIterations(int(20 + smoothing * 40))
        sinc.SetPassBand(10.0 ** (-4.0 * smoothing))
        sinc.BoundarySmoothingOff()
        sinc.FeatureEdgeSmoothingOff()
        sinc.NonManifoldSmoothingOn()
        sinc.NormalizeCoordinatesOn()
        sinc.Update()
        mesh = sinc.GetOutput()
    direction = np.array(mask.GetDirection()).reshape(3, 3) * mask.GetSpacing()
    matrix = vtk.vtkMatrix4x4()
    for r in range(3):
        for c in range(3):
            matrix.SetElement(r, c, direction[r, c])
        matrix.SetElement(r, 3, mask.GetOrigin()[r])
    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix)
    mesh = transform_mesh(mesh, transform)
    if signed_volume(mesh) < 0:
        reverse = vtk.vtkReverseSense()
        reverse.SetInputData(mesh)
        reverse.ReverseCellsOn()
        reverse.Update()
        mesh = reverse.GetOutput()
    return mesh


def voxel_remesh(mesh, size_mm: float, smoothing: float = 0.5) -> vtk.vtkPolyData:
    """Refaz a malha a partir de voxels, para fechar pequenos defeitos.

    Detalhes e paredes menores que o voxel se perdem; confira a área e o volume.
    """
    if size_mm <= 0:
        raise Forensics3DError("O tamanho do voxel deve ser positivo")
    bounds = np.array(mesh.GetBounds()).reshape(3, 2)
    origin = bounds[:, 0] - 2 * size_mm
    dims = np.ceil((bounds[:, 1] - bounds[:, 0]) / size_mm).astype(int) + 5
    if np.prod(dims.astype(float)) > 1e9:
        raise Forensics3DError("Voxel pequeno demais para o tamanho da malha")
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(mesh)
    stencil.SetOutputOrigin(origin)
    stencil.SetOutputSpacing([size_mm] * 3)
    stencil.SetOutputWholeExtent(0, dims[0] - 1, 0, dims[1] - 1, 0, dims[2] - 1)
    to_image = vtk.vtkImageStencilToImage()
    to_image.SetInputConnection(stencil.GetOutputPort())
    to_image.SetInsideValue(1)
    to_image.SetOutsideValue(0)
    to_image.SetOutputScalarTypeToUnsignedChar()
    to_image.Update()
    values = vtk_to_numpy(to_image.GetOutput().GetPointData().GetScalars()).reshape(dims[::-1])
    mask = sitk.GetImageFromArray(values)
    mask.SetSpacing([size_mm] * 3)
    mask.SetOrigin(origin.tolist())
    return mask_to_mesh(keep_islands(mask), smoothing)
