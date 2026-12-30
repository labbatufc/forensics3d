"""Leitura e gravação de malhas, volumes e landmarks (LPS, mm)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk

from . import Forensics3DError

_READERS = {".stl": vtk.vtkSTLReader, ".ply": vtk.vtkPLYReader, ".obj": vtk.vtkOBJReader, ".vtp": vtk.vtkXMLPolyDataReader}
_WRITERS = {".stl": vtk.vtkSTLWriter, ".ply": vtk.vtkPLYWriter, ".obj": vtk.vtkOBJWriter, ".vtp": vtk.vtkXMLPolyDataWriter}


def _require(path) -> Path:
    path = Path(path)
    if not path.exists():
        raise Forensics3DError(f"Arquivo não encontrado: {path}")
    return path


def _output(path) -> Path:
    path = Path(path)
    if not path.parent.is_dir():
        raise Forensics3DError(f"A pasta de saída não existe: {path.parent}")
    return path


def read_mesh(path) -> vtk.vtkPolyData:
    path = _require(path)
    if path.suffix.lower() not in _READERS:
        raise Forensics3DError(f"Formato de malha não aceito: {path.suffix}. Use {', '.join(_READERS)}")
    reader = _READERS[path.suffix.lower()]()
    reader.SetFileName(str(path))
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(reader.GetOutputPort())
    tri.PassVertsOff()
    tri.PassLinesOff()
    tri.Update()
    if tri.GetOutput().GetNumberOfPolys() == 0:
        raise Forensics3DError(f"A malha não contém faces: {path}")
    return tri.GetOutput()


def write_mesh(mesh: vtk.vtkPolyData, path) -> None:
    path = _output(path)
    if path.suffix.lower() not in _WRITERS:
        raise Forensics3DError(f"Formato de malha não aceito: {path.suffix}. Use {', '.join(_WRITERS)}")
    writer = _WRITERS[path.suffix.lower()]()
    writer.SetFileName(str(path))
    writer.SetInputData(mesh)
    if path.suffix.lower() == ".stl":
        writer.SetFileTypeToBinary()
        writer.SetHeader("forensics3d;SPACE=LPS")
    if not writer.Write():
        raise Forensics3DError(f"Não foi possível gravar {path}")


def read_volume(path, series: str | None = None) -> sitk.Image:
    """Lê NRRD, NIfTI ou outro formato do ITK, ou uma pasta com uma série DICOM."""
    path = _require(path)
    if not path.is_dir():
        try:
            image = sitk.ReadImage(str(path))
        except RuntimeError as error:
            raise Forensics3DError(f"Não foi possível ler o volume {path}") from error
    else:
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        if not ids:
            raise Forensics3DError(f"Nenhuma série DICOM em {path}")
        if series is None and len(ids) > 1:
            raise Forensics3DError("A pasta tem mais de uma série. Escolha com --series:\n  " + "\n  ".join(ids))
        if series is not None and series not in ids:
            raise Forensics3DError(f"Série não encontrada: {series}")
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path), series or ids[0]))
        image = reader.Execute()
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise Forensics3DError("O volume precisa ser 3D e ter um só canal")
    return image


def read_landmarks(path) -> list[tuple[str, np.ndarray]]:
    """Lê .mrk.json, .fcsv ou .csv (label,x,y,z em LPS). Pontos não definidos são omitidos."""
    path = _require(path)
    name = path.name.lower()
    out: list[tuple[str, np.ndarray]] = []
    try:
        if name.endswith(".json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            for markup in data["markups"]:
                system = markup.get("coordinateSystem", "LPS")
                for cp in markup.get("controlPoints", []):
                    if cp.get("positionStatus", "defined") == "defined":
                        out.append((cp.get("label", ""), _to_lps(cp["position"], system)))
        elif name.endswith(".fcsv"):
            system = "RAS"
            columns = ["id", "x", "y", "z", "ow", "ox", "oy", "oz", "vis", "sel", "lock", "label"]
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("#"):
                    if "CoordinateSystem" in line:
                        system = line.split("=")[1].strip()
                    elif "columns" in line:
                        columns = [c.strip() for c in line.split("=")[1].split(",")]
                elif line.strip():
                    rows.append(line)
            for row in csv.reader(rows):
                rec = dict(zip(columns, row))
                out.append((rec.get("label", ""), _to_lps([rec["x"], rec["y"], rec["z"]], system)))
        elif name.endswith(".csv"):
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for rec in csv.DictReader(handle):
                    out.append((rec["label"], _to_lps([rec["x"], rec["y"], rec["z"]], "LPS")))
        else:
            raise Forensics3DError("Landmarks devem estar em .mrk.json, .fcsv ou .csv")
    except (KeyError, ValueError, TypeError, IndexError) as error:
        raise Forensics3DError(f"Arquivo de landmarks inválido: {path} ({error!r})") from error
    if not out:
        raise Forensics3DError(f"Nenhum landmark definido em {path}")
    return out


def _to_lps(position, system: str) -> np.ndarray:
    point = np.array([float(v) for v in position])
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"posição inválida: {position}")
    if system in ("RAS", "0"):
        return point * [-1, -1, 1]
    if system in ("LPS", "1"):
        return point
    raise ValueError(f"sistema de coordenadas não aceito: {system}")


def write_landmarks(landmarks, path) -> None:
    """Grava .mrk.json (abre no Slicer) ou .csv."""
    path = _output(path)
    if path.name.lower().endswith(".mrk.json"):
        points = [
            {"id": str(i), "label": label, "position": [float(v) for v in p], "positionStatus": "defined"}
            for i, (label, p) in enumerate(landmarks, 1)
        ]
        schema = "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#"
        doc = {"@schema": schema, "markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm", "controlPoints": points}]}
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    elif path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["label", "x", "y", "z"])
            writer.writerows([label, *map(repr, map(float, p))] for label, p in landmarks)
    else:
        raise Forensics3DError("Grave landmarks em .mrk.json ou .csv")
