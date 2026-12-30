"""Linha de comando do forensics3d."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import Forensics3DError, __version__, fracture, io, landmarks, mixture, mni, reconstruct, segment, surface


def _measure(a):
    return [{"arquivo": m, **surface.measure(io.read_mesh(m))} for m in a.mesh]


def _clean(a):
    mesh = surface.clean(io.read_mesh(a.mesh))
    if a.largest:
        mesh = surface.largest(mesh)
    if a.decimate:
        mesh = surface.decimate(mesh, a.decimate)
    if a.smooth:
        mesh = surface.smooth(mesh)
    if a.voxel:
        mesh = segment.voxel_remesh(mesh, a.voxel)
    if a.fill_holes is not None:
        mesh = surface.fill_holes(mesh, a.fill_holes)
    io.write_mesh(mesh, a.out)
    return {"saida": a.out, **surface.measure(mesh)}


def _mirror(a):
    mesh = surface.mirror(io.read_mesh(a.mesh), a.axis, a.origin)
    io.write_mesh(mesh, a.out)
    return {"saida": a.out, "eixo": a.axis, "origem": list(a.origin)}


def _segment(a):
    image = io.read_volume(a.volume, a.series)
    mask = segment.threshold_mask(image, a.lower, a.upper)
    if a.median:
        mask = segment.median(mask, a.median)
    mask = segment.keep_islands(mask, a.islands, a.min_volume)
    mesh = segment.mask_to_mesh(mask, a.smoothing, a.decimate)
    io.write_mesh(mesh, a.out)
    voxels = int(np.count_nonzero(io.sitk.GetArrayViewFromImage(mask)))
    voxel_cm3 = voxels * float(np.prod(mask.GetSpacing())) / 1000
    return {"saida": a.out, "volume_cm3_voxels": voxel_cm3, **surface.measure(mesh)}


def _register(a):
    labels, fixed, moving = landmarks.pair(io.read_landmarks(a.fixed), io.read_landmarks(a.moving), a.match)
    t = landmarks.fit(fixed, moving, a.type)
    landmarks.save_transform(fixed, moving, a.type, a.out)
    loo = landmarks.leave_one_out(fixed, moving, a.type)
    return {
        "saida": a.out,
        "tipo": a.type,
        "pares": len(labels),
        "rms_ajuste_mm": landmarks.rms(landmarks.transform_points(t, moving), fixed),
        "rms_deixando_um_fora_mm": None if loo is None else float(np.sqrt((loo**2).mean())),
        "erro_deixando_um_fora_mm": None if loo is None else dict(zip(labels, loo.tolist())) if len(set(labels)) == len(labels) else loo.tolist(),
    }


def _apply(a):
    t = landmarks.load_transform(a.transform)
    if a.input.lower().endswith((".json", ".fcsv", ".csv")):
        points = io.read_landmarks(a.input)
        moved = landmarks.transform_points(t, [p for _, p in points])
        io.write_landmarks([(label, p) for (label, _), p in zip(points, moved)], a.out)
    else:
        io.write_mesh(surface.transform_mesh(io.read_mesh(a.input), t), a.out)
    return {"saida": a.out}


def _curve(a):
    points = np.array([p for _, p in io.read_landmarks(a.landmarks)])
    mesh = surface.clean(io.read_mesh(a.mesh)) if a.mesh else None
    return {"pontos": len(points), "modo": a.mode, "comprimento_mm": landmarks.curve_length(points, a.mode, mesh)}


def _fracture(a):
    mesh = io.read_mesh(a.mesh)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise Forensics3DError(f"A pasta de saída não está vazia: {out}")
    parts = fracture.fracture(mesh, a.pieces, a.seed, a.thickness_exponent, a.stretch)
    result = fracture.report(mesh, parts)
    out.mkdir(parents=True, exist_ok=True)
    kept, small = [], [r for r in result["fragmentos"] if r["volume_cm3"] < a.min_volume]
    for row, part in zip(result["fragmentos"], parts):
        if row["volume_cm3"] < a.min_volume:
            continue
        name = f"fragmento_{row['id']:03d}"
        io.write_mesh(part.mesh, out / f"{name}.{a.format}")
        if a.points:
            np.savez_compressed(out / f"{name}.npz", **fracture.point_cloud(part, a.points, a.seed))
        kept.append(row)
    result = {"origem": a.mesh, "semente_aleatoria": a.seed, "sementes": a.pieces, "expoente_espessura": a.thickness_exponent,
              "anisotropia": list(a.stretch), **result, "fragmentos": kept,
              "lascas_nao_gravadas": {"quantidade": len(small), "volume_cm3": sum(r["volume_cm3"] for r in small)}}
    (out / "relatorio.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "fragmentos.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["id", "semente", "volume_cm3", "area_externa_cm2", "area_fratura_cm2"])
        writer.writeheader()
        writer.writerows(kept)
    return result


def _training(a):
    """Lê a pasta de landmarks e exige os mesmos nomes em todos os indivíduos."""
    folder = Path(a.folder)
    files = sorted(f for f in folder.glob("*") if f.name.lower().endswith((".mrk.json", ".fcsv", ".csv")))
    if not files:
        raise Forensics3DError(f"Nenhum arquivo de landmarks em {folder}")
    labels, configs = None, []
    for f in files:
        points = io.read_landmarks(f)
        table = dict(points)
        if len(table) != len(points):
            raise Forensics3DError(f"Nomes repetidos em {f}")
        labels = labels or list(table)
        if set(table) != set(labels):
            raise Forensics3DError(f"{f.name} não tem os mesmos landmarks de {files[0].name}")
        configs.append([table[k] for k in labels])
    pairs = []
    if a.pairs:
        for line in io._require(a.pairs).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                pair = [v.strip() for v in line.split(",")]
                if len(pair) != 2:
                    raise Forensics3DError(f"Linha inválida em {a.pairs}: {line}")
                pairs.append(pair)
    return np.array(configs), labels, reconstruct.mirror_index(labels, pairs)


def _atlas(a):
    configs, labels, mirror = _training(a)
    atlas = reconstruct.calibrated_atlas(configs, labels, mirror, a.seed)
    atlas.save(a.out)
    return {"saida": a.out, "individuos": len(configs), "landmarks": len(labels), "modos": atlas.modes.shape[1],
            "ruido_mm": atlas.noise**0.5, "fator_calibracao": atlas.inflation}


def _reconstruct(a):
    atlas = reconstruct.Atlas.load(a.atlas)
    present = dict(io.read_landmarks(a.landmarks))
    unknown = set(present) - set(atlas.labels)
    if unknown:
        raise Forensics3DError(f"Landmarks fora do atlas: {', '.join(sorted(unknown))}")
    x = np.array([present.get(k, [np.nan] * 3) for k in atlas.labels], float)
    full, cov = reconstruct.reconstruct(atlas, x)
    io.write_landmarks(list(zip(atlas.labels, full)), a.out)
    if a.distances:
        with io._output(a.distances).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["", *atlas.labels])
            writer.writerows([k, *map(float, row)] for k, row in zip(atlas.labels, reconstruct.ild(full)))
    return {"saida": a.out, "presentes": len(present),
            "estimados": {k: {"posicao_lps_mm": full[i].tolist(), "raio_95_mm": reconstruct.radius95(cov[i])}
                          for i, k in enumerate(atlas.labels) if k not in present}}


def _evaluate(a):
    configs, labels, mirror = _training(a)
    return {"individuos": len(configs), "landmarks": len(labels), "perda": a.loss,
            "resultados": reconstruct.evaluate(configs, labels, mirror, a.hidden, a.repeats, a.seed, region=a.loss == "regiao")}


def _landmark_dict(path):
    points = io.read_landmarks(path)
    table = dict(points)
    if len(table) != len(points) or "" in table:
        raise Forensics3DError(f"Nomes de landmarks vazios ou repetidos em {path}")
    return table


def _mixture(a):
    mesh = mixture.light(io.read_mesh(a.mesh))
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise Forensics3DError(f"A pasta de saída não está vazia: {out}")
    if a.individuals < 1 or not 0 < a.survival <= 1:
        raise Forensics3DError("Use ao menos um indivíduo e sobrevivência entre 0 e 1")
    lm = mixture.spread_landmarks(mesh)
    items = mixture.make_mixture(mesh, lm, a.individuals, a.pieces, a.survival, a.seed)
    (out / "fragmentos").mkdir(parents=True, exist_ok=True)
    io.write_mesh(mesh, out / "referencia.ply")
    io.write_landmarks(list(lm.items()), out / "referencia.mrk.json")
    for name, part, present, _ in items:
        io.write_mesh(part, out / "fragmentos" / f"{name}.ply")
        if present:
            io.write_landmarks(list(present.items()), out / "fragmentos" / f"{name}.mrk.json")
    truth = {"individuos_criados": a.individuals, "individuo_de_cada_fragmento": {n: w + 1 for n, _, _, w in items}}
    (out / "gabarito.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return {"saida": a.out, "fragmentos": len(items), "individuos": a.individuals}


def _mni(a):
    ref = mni.Reference(io.read_mesh(a.reference), _landmark_dict(a.reference_landmarks))
    folder = Path(a.folder)
    files = sorted(f for f in folder.glob("*") if f.suffix.lower() in (".ply", ".stl", ".obj", ".vtp"))
    if not files:
        raise Forensics3DError(f"Nenhuma malha em {folder}")
    if len({f.stem for f in files}) != len(files):
        raise Forensics3DError("Há malhas com o mesmo nome e extensões diferentes")
    items, missing = [], []
    for f in files:
        marks = [p for e in (".mrk.json", ".fcsv", ".csv") if (p := f.with_name(f.stem + e)).exists()]
        if marks:
            items.append((f.stem, io.read_mesh(f), _landmark_dict(marks[0])))
        else:
            missing.append((f.stem, "sem arquivo de landmarks"))
    placed, skipped, conflicts = mni.analyse(ref, items, a.margin, a.min_overlap, a.min_share)
    result = mni.mni(conflicts)
    names = [p.name for p in placed]
    center = ref.points[:, 0].min() / 2 + ref.points[:, 0].max() / 2
    pairs = []
    for i, p in enumerate(placed):
        for j in range(i):
            if conflicts[i, j]:
                pairs.append({"a": names[j], "b": names[i], "sobreposicao_cm2": mni.overlap_cm2(ref, p, placed[j])})
    report = {
        # Havendo fragmentos, existe ao menos um indivíduo, mesmo que nenhum tenha sido posicionado.
        "mni": max(1, result["mni"]),
        "exato_para_os_conflitos": result["exato"],
        "limite_superior": result.get("limite_superior", 0),
        "evidencia": [names[i] for i in result["evidencia"]],
        "grupos_compativeis": {n: int(g) + 1 for n, g in zip(names, result["grupos"])},
        "contagem_por_zonas": mni.zone_count(ref, placed),
        "conflitos": pairs,
        "posicionados": [{"nome": p.name, "escala": p.scale, "residuo_mm": p.residual,
                          "area_coberta_cm2": float(p.cover.sum() * ref.patch / 100)} for p in placed],
        "nao_posicionados": dict([*missing, *skipped]),
    }
    if a.mirror:
        report["comparacao_espelhada_mm"] = [
            {"a": names[i], "b": names[j], "distancia_mm": d}
            for i in range(len(placed)) for j in range(i)
            if (d := mni.mirrored_distance(placed[i], placed[j], float(center))) is not None]
    if a.out:
        io._output(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forensics3d", description="Fragmentos ósseos 3D: segmentação, medidas, registro, quebra virtual, landmarks e MNI. Unidades em mm, coordenadas LPS.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True, metavar="comando")

    c = sub.add_parser("measure", help="área (cm²), volume (cm³) e verificação de malha estanque")
    c.add_argument("mesh", nargs="+")
    c.set_defaults(run=_measure)

    c = sub.add_parser("segment", help="gera malha a partir de tomografia (DICOM, NRRD, NIfTI)")
    c.add_argument("volume", help="arquivo ou pasta DICOM")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--lower", type=float, required=True, help="limiar inferior, em HU para TC")
    c.add_argument("--upper", type=float)
    c.add_argument("--islands", type=int, default=1, help="quantas ilhas manter, da maior para a menor (padrão 1)")
    c.add_argument("--min-volume", type=float, default=0, help="descarta ilhas menores, em mm³")
    c.add_argument("--median", type=float, default=0, help="filtro de mediana, em mm")
    c.add_argument("--smoothing", type=float, default=0.5, help="suavização da superfície, de 0 a 1 (padrão 0.5)")
    c.add_argument("--decimate", type=float, default=0, help="fração de faces a remover")
    c.add_argument("--series", help="UID da série DICOM")
    c.set_defaults(run=_segment)

    c = sub.add_parser("clean", help="limpa e repara a malha")
    c.add_argument("mesh")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--largest", action="store_true", help="mantém só o maior componente")
    c.add_argument("--decimate", type=float, default=0, help="fração de faces a remover")
    c.add_argument("--voxel", type=float, default=0, metavar="MM", help="refaz a malha por voxels deste tamanho, para torná-la estanque")
    c.add_argument("--smooth", action="store_true", help="suavização de Taubin")
    c.add_argument("--fill-holes", type=float, metavar="MM", help="fecha furos até este tamanho")
    c.set_defaults(run=_clean)

    c = sub.add_parser("mirror", help="espelha a malha, para comparar lados")
    c.add_argument("mesh")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--axis", choices="xyz", default="x", help="x inverte esquerda e direita (padrão)")
    c.add_argument("--origin", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"))
    c.set_defaults(run=_mirror)

    c = sub.add_parser("register", help="alinha landmarks móveis aos fixos")
    c.add_argument("--fixed", required=True)
    c.add_argument("--moving", required=True)
    c.add_argument("--type", choices=landmarks.KINDS, default="rigid")
    c.add_argument("--match", choices=("label", "order"), default="label", help="forma pares por nome ou por ordem")
    c.add_argument("-o", "--out", required=True, help=".tfm para linear, .json para tps")
    c.set_defaults(run=_register)

    c = sub.add_parser("apply", help="aplica a transformação a malha ou landmarks")
    c.add_argument("transform")
    c.add_argument("input")
    c.add_argument("-o", "--out", required=True)
    c.set_defaults(run=_apply)

    c = sub.add_parser("curve", help="comprimento de uma curva por landmarks, em ordem")
    c.add_argument("landmarks")
    c.add_argument("--mode", choices=("linear", "spline", "surface"), default="linear")
    c.add_argument("--mesh", help="malha para o modo surface")
    c.set_defaults(run=_curve)

    c = sub.add_parser("fracture", help="quebra virtual reprodutível de malha estanque")
    c.add_argument("mesh")
    c.add_argument("-o", "--out", required=True, help="pasta de saída, nova ou vazia")
    c.add_argument("--pieces", type=int, default=8, help="número de sementes de Voronoi (padrão 8)")
    c.add_argument("--seed", type=int, default=1, help="semente aleatória (padrão 1)")
    c.add_argument("--thickness-exponent", type=float, default=1.0, help="0 ignora a espessura; valores maiores concentram a quebra nas regiões finas")
    c.add_argument("--stretch", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("X", "Y", "Z"), help="alongamento dos fragmentos em cada eixo")
    c.add_argument("--min-volume", type=float, default=0.01, help="não grava lascas menores, em cm³ (padrão 0.01)")
    c.add_argument("--points", type=int, default=0, help="grava nuvem com este número de pontos por fragmento")
    c.add_argument("--format", choices=("ply", "stl", "obj", "vtp"), default="ply")
    c.set_defaults(run=_fracture)

    for name, run, text in (("atlas", _atlas, "constrói o atlas a partir de uma pasta de landmarks"),
                            ("evaluate", _evaluate, "mede o erro com landmarks ocultos, por validação cruzada")):
        c = sub.add_parser(name, help=text)
        c.add_argument("folder", help="um arquivo de landmarks por indivíduo")
        c.add_argument("--pairs", help="CSV sem cabeçalho com os pares direita,esquerda")
        c.add_argument("--seed", type=int, default=1)
        if name == "atlas":
            c.add_argument("-o", "--out", required=True, help="arquivo .json")
        else:
            c.add_argument("--hidden", type=float, nargs="+", default=(0.4, 0.5, 0.6), help="frações ocultas")
            c.add_argument("--repeats", type=int, default=20)
            c.add_argument("--loss", choices=("regiao", "acaso"), default="regiao")
        c.set_defaults(run=run)

    c = sub.add_parser("reconstruct", help="estima landmarks ausentes, com raio de 95%%")
    c.add_argument("atlas")
    c.add_argument("landmarks", help="landmarks presentes no fragmento")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--distances", help="CSV com as distâncias entre todos os landmarks")
    c.set_defaults(run=_reconstruct)

    c = sub.add_parser("mni", help="número mínimo de indivíduos em fragmentos misturados")
    c.add_argument("reference", help="malha do crânio de referência")
    c.add_argument("reference_landmarks")
    c.add_argument("folder", help="pasta com malhas e landmarks de mesmo nome (frag1.ply, frag1.mrk.json)")
    c.add_argument("-o", "--out", help="grava o relatório em .json")
    c.add_argument("--margin", type=float, default=10.0, help="faixa ignorada junto às bordas, em mm (padrão 10)")
    c.add_argument("--min-overlap", type=float, default=3.0, help="sobreposição mínima, em cm² (padrão 3)")
    c.add_argument("--min-share", type=float, default=0.05, help="fração mínima do menor fragmento (padrão 0.05)")
    c.add_argument("--mirror", action="store_true", help="inclui a comparação com o lado oposto, sem usá-la no MNI")
    c.set_defaults(run=_mni)

    c = sub.add_parser("mixture", help="cria uma mistura sintética com gabarito")
    c.add_argument("mesh", help="crânio estanque")
    c.add_argument("-o", "--out", required=True, help="pasta de saída, nova ou vazia")
    c.add_argument("--individuals", type=int, default=3)
    c.add_argument("--pieces", type=int, default=10, help="sementes de Voronoi por indivíduo")
    c.add_argument("--survival", type=float, default=0.6, help="probabilidade de cada fragmento ser preservado")
    c.add_argument("--seed", type=int, default=1)
    c.set_defaults(run=_mixture)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = args.run(args)
    except Forensics3DError as error:
        print(f"forensics3d: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
