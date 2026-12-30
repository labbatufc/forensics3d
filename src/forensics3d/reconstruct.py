"""Estimativa de landmarks ausentes com atlas estatístico, TPS e simetria bilateral.

O atlas é um modelo gaussiano (PCA) das configurações alinhadas por Procrustes.
A versão espelhada de cada indivíduo entra no ajuste, o que impõe simetria média
ao atlas sem obrigar cada crânio a ser simétrico. Os landmarks ausentes são a
esperança condicional do modelo dados os presentes; a covariância condicional
fornece a região de 95%.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import Forensics3DError
from .io import _output, _require
from .landmarks import fit, transform_points

CHI2_3_95 = 7.814727903251179  # quantil 0,95 de qui-quadrado com 3 graus de liberdade
METHODS = ("ssm", "ssm_sem_simetria", "tps", "espelho", "media")


def align(source, target, scaling: bool = False):
    """Escala, rotação e translação que levam source a target por mínimos quadrados."""
    ms, mt = source.mean(axis=0), target.mean(axis=0)
    a, b = source - ms, target - mt
    u, d, vt = np.linalg.svd(b.T @ a)
    s = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        s[2] = -1
    r = (u * s) @ vt
    scale = (d * s).sum() / (a**2).sum() if scaling else 1.0
    return scale, r, mt - scale * r @ ms


def procrustes(configs, iterations: int = 50):
    """GPA sem escala: o tamanho permanece como variação do modelo."""
    mean = configs[0] - configs[0].mean(axis=0)
    for _ in range(iterations):
        aligned = []
        for c in configs:
            _, r, t = align(c, mean)
            aligned.append(c @ r.T + t)
        aligned = np.array(aligned)
        new = aligned.mean(axis=0)
        new -= new.mean(axis=0)
        done = np.abs(new - mean).max() < 1e-8 * np.abs(new).max()
        mean = new
        if done:
            break
    return aligned, mean


@dataclass
class Atlas:
    labels: list[str]
    mirror: np.ndarray  # índice do landmark homólogo do outro lado
    mean: np.ndarray
    modes: np.ndarray  # (3n, k), já multiplicados pelo desvio-padrão
    noise: float  # variância residual por coordenada, em mm²
    inflation: float = 1.0  # fator de calibração da covariância

    def save(self, path) -> None:
        doc = {"tipo": "atlas", "labels": self.labels, "mirror": self.mirror.tolist(), "mean": self.mean.tolist(),
               "modes": self.modes.tolist(), "noise": self.noise, "inflation": self.inflation}
        _output(path).write_text(json.dumps(doc), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Atlas":
        try:
            d = json.loads(Path(_require(path)).read_text(encoding="utf-8"))
            return cls(list(d["labels"]), np.array(d["mirror"], int), np.array(d["mean"], float),
                       np.array(d["modes"], float).reshape(3 * len(d["labels"]), -1), float(d["noise"]), float(d["inflation"]))
        except (KeyError, ValueError, TypeError) as error:
            raise Forensics3DError(f"Atlas inválido: {path}") from error


def mirror_index(labels, pairs) -> np.ndarray:
    index = np.arange(len(labels))
    used = set()
    for a, b in pairs:
        if a not in labels or b not in labels:
            raise Forensics3DError(f"Par bilateral com nome desconhecido: {a}, {b}")
        if a == b or used & {a, b}:
            raise Forensics3DError(f"Par bilateral repetido: {a}, {b}")
        used |= {a, b}
        i, j = labels.index(a), labels.index(b)
        index[i], index[j] = j, i
    return index


def build_atlas(configs, labels, mirror=None, variance: float = 0.95, symmetric: bool = True) -> Atlas:
    configs = np.asarray(configs, float)
    if len(configs) < 5:
        raise Forensics3DError("O atlas exige ao menos cinco indivíduos")
    if not np.isfinite(configs).all():
        raise Forensics3DError("O atlas exige indivíduos completos")
    mirror = np.arange(len(labels)) if mirror is None else np.asarray(mirror)
    originals = len(configs)
    # Sem pares bilaterais, o reflexo trocaria os lados do crânio e deformaria a média.
    if symmetric and (mirror != np.arange(len(labels))).any():
        configs = np.concatenate([configs, configs[:, mirror] * [-1, 1, 1]])
    aligned, mean = procrustes(configs)
    x = (aligned - mean).reshape(len(aligned), -1)
    x -= x.mean(axis=0)
    _, d, vt = np.linalg.svd(x, full_matrices=False)
    var = d**2 / (len(x) * (originals - 1) / originals)
    dof = 3 * len(labels) - 6
    k = int(np.searchsorted(np.cumsum(var) / var.sum(), variance) + 1)
    k = max(1, min(k, originals - 2, dof - 1))
    noise = float(max(var[k:].sum() / (dof - k), 1e-6))
    # Formulação de PCA probabilística: a variância residual sai dos modos.
    scale = np.sqrt(np.maximum(var[:k] - noise, 0))
    return Atlas(list(labels), mirror, mean, vt[:k].T * scale, noise)


def _pose_basis(points) -> np.ndarray:
    """Deslocamentos de translação e rotação infinitesimais, (3n, 6)."""
    n = len(points)
    basis = np.zeros((n, 3, 6))
    basis[:, :, :3] = np.eye(3)
    for k, axis in enumerate(np.eye(3)):
        basis[:, :, 3 + k] = np.cross(axis, points) / 50  # 1 unidade corresponde a cerca de 1 mm a 50 mm
    return basis.reshape(3 * n, 6)


def _posterior(atlas: Atlas, observed, seen, shape):
    """Forma e pose estimadas em conjunto; a pose tem distribuição prévia quase plana."""
    idx = np.repeat(seen, 3)
    k = atlas.modes.shape[1]
    basis = np.hstack([atlas.modes, _pose_basis(shape)])
    w = basis[idx]
    prior = np.diag(np.r_[np.ones(k), np.full(6, 1e-6)])
    cov = np.linalg.inv(prior + w.T @ w / atlas.noise)
    z = cov @ w.T @ (observed - atlas.mean[seen]).ravel() / atlas.noise
    new_shape = atlas.mean + (atlas.modes @ z[:k]).reshape(-1, 3)
    full = atlas.mean + (basis @ z).reshape(-1, 3)
    return new_shape, full, basis, cov


def reconstruct(atlas: Atlas, points, method: str = "ssm", iterations: int = 100):
    """points: (n, 3) com NaN nos ausentes. Devolve pontos completos e covariâncias (n, 3, 3) em mm²."""
    points = np.asarray(points, float)
    seen = np.isfinite(points).all(axis=1)
    if seen.sum() < 4:
        raise Forensics3DError(f"São necessários ao menos 4 landmarks presentes; há {int(seen.sum())}")
    sv = np.linalg.svd(points[seen] - points[seen].mean(axis=0), compute_uv=False)
    if sv[1] < 1e-3 * sv[0]:
        raise Forensics3DError("Os landmarks presentes são colineares")
    cov = np.zeros((len(points), 3, 3))
    out = points.copy()
    if seen.all():
        return out, cov

    if method.startswith("ssm"):
        shape = atlas.mean
        for _ in range(iterations):
            _, r, t = align(points[seen], shape[seen])
            new, full, basis, cov_z = _posterior(atlas, points[seen] @ r.T + t, seen, shape)
            step = np.abs(new - shape).max()
            shape = new
            if step < 1e-5:
                break
        out[~seen] = (full[~seen] - t) @ r
        for i in np.flatnonzero(~seen):
            w = basis[3 * i : 3 * i + 3]
            cov[i] = atlas.inflation * r.T @ (w @ cov_z @ w.T + atlas.noise * np.eye(3)) @ r
        return out, cov
    if method == "tps":
        t = fit(points[seen], atlas.mean[seen], "tps")
        out[~seen] = transform_points(t, atlas.mean[~seen])
        return out, None
    _, r, t = align(atlas.mean[seen], points[seen])
    base = atlas.mean @ r.T + t
    out[~seen] = base[~seen]
    if method == "espelho":
        # Reflete a própria configuração e usa o lado homólogo quando ele existe.
        both = seen & seen[atlas.mirror]
        if both.sum() >= 4:
            source, target = points[atlas.mirror][both], points[both]
            if np.linalg.svd(source - source.mean(0), compute_uv=False)[2] > 1e-3:
                _, r, t = align(source * [-1, 1, 1], target)
                have = ~seen & seen[atlas.mirror]
                out[have] = (points[atlas.mirror][have] * [-1, 1, 1]) @ r.T + t
        return out, None
    if method != "media":
        raise Forensics3DError(f"Método não aceito: {method}")
    return out, None


def hide(config, count: int, rng, region: bool) -> np.ndarray:
    """Índices ocultos: vizinhança de um landmark sorteado ou escolha ao acaso."""
    if region:
        return np.argsort(np.linalg.norm(config - config[rng.integers(len(config))], axis=1))[:count]
    return rng.choice(len(config), count, replace=False)


def calibrated_atlas(configs, labels, mirror=None, seed: int = 1, folds: int = 5, symmetric: bool = True) -> Atlas:
    """Atlas com covariância ajustada por validação cruzada interna.

    Em amostras pequenas a covariância do modelo é otimista. O fator leva o
    quantil de 95% das distâncias de Mahalanobis, em indivíduos fora do ajuste,
    ao valor teórico; ele nunca reduz a incerteza.
    """
    configs = np.asarray(configs, float)
    atlas = build_atlas(configs, labels, mirror, symmetric=symmetric)
    n, p = configs.shape[:2]
    if p < 5 or n < 10:
        return atlas
    rng = np.random.default_rng(seed)
    group = rng.permutation(n) % folds
    distances = []
    for g in range(folds):
        inner = build_atlas(configs[group != g], labels, mirror, symmetric=symmetric)
        for c in configs[group == g]:
            for trial in range(6):
                gone = hide(c, int(rng.integers(1, max(2, min(p - 4, round(0.6 * p)) + 1))), rng, trial % 2 == 0)
                x = c.copy()
                x[gone] = np.nan
                try:
                    est, cov = reconstruct(inner, x)
                except Forensics3DError:
                    continue
                distances += [np.array((est[j] - c[j]) @ np.linalg.solve(cov[j], est[j] - c[j])) for j in gone]
    if distances:
        atlas.inflation = float(max(1.0, np.quantile(distances, 0.95) / CHI2_3_95))
    return atlas


def radius95(cov) -> float:
    """Maior semieixo do elipsoide de 95%, em mm."""
    return float(np.sqrt(CHI2_3_95 * np.linalg.eigvalsh(cov)[-1]))


def ild(points) -> np.ndarray:
    """Matriz de distâncias entre landmarks."""
    return np.linalg.norm(points[:, None] - points[None], axis=2)


def evaluate(configs, labels, mirror, hidden=(0.4, 0.5, 0.6), repeats: int = 20, seed: int = 1, folds: int = 10,
             region: bool = True, methods=METHODS) -> dict:
    """Validação cruzada por indivíduo com landmarks ocultos.

    region=True oculta os landmarks mais próximos de um ponto sorteado, como
    ocorre na perda de uma parte do osso; region=False oculta ao acaso.
    """
    configs = np.asarray(configs, float)
    rng = np.random.default_rng(seed)
    n, p = configs.shape[:2]
    if n < max(folds, 10):
        raise Forensics3DError("A avaliação exige ao menos dez indivíduos e um por grupo")
    group = np.empty(n, int)
    group[rng.permutation(n)] = np.arange(n) % folds
    err = {(h, m): [] for h in hidden for m in methods}
    who = {h: [] for h in hidden}
    inside = {h: [] for h in hidden}
    for g in range(folds):
        train = configs[group != g]
        atlases = {True: calibrated_atlas(train, labels, mirror, seed), False: build_atlas(train, labels, mirror, symmetric=False)}
        for i in np.flatnonzero(group == g):
            for h in hidden:
                miss = min(p - 4, max(1, round(h * p)))
                for _ in range(repeats):
                    gone = hide(configs[i], miss, rng, region)
                    x = configs[i].copy()
                    x[gone] = np.nan
                    try:
                        results = {m: reconstruct(atlases[m != "ssm_sem_simetria"], x, m) for m in methods}
                    except Forensics3DError:
                        continue
                    who[h].append(i)
                    for m, (est, cov) in results.items():
                        d = est[gone] - configs[i][gone]
                        err[h, m].append(np.linalg.norm(d, axis=1).mean())
                        if m == "ssm":
                            maha = [v @ np.linalg.solve(cov[j], v) for v, j in zip(d, gone)]
                            inside[h].append(np.mean(np.array(maha) <= CHI2_3_95))
    out = {}
    for h in hidden:
        ids = np.array(who[h])
        rows = {}
        for m in methods:
            e = np.array(err[h, m])
            per = np.array([e[ids == i].mean() for i in np.unique(ids)])
            boot = rng.choice(per, (2000, len(per))).mean(axis=1)
            rows[m] = {"erro_medio_mm": float(per.mean()), "ic95": np.percentile(boot, [2.5, 97.5]).tolist(),
                       "p95_mm": float(np.percentile(e, 95))}
        out[f"{h:.0%}"] = {"ocultos": min(p - 4, max(1, round(h * p))), "casos": len(ids), "metodos": rows,
                           "cobertura_95_ssm": float(np.mean(inside[h])) if inside[h] else None}
    return out
