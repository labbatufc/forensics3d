"""Número mínimo de indivíduos (MNI) em fragmentos cranianos misturados.

Cada fragmento é posicionado sobre um crânio de referência por landmarks e
refinado por ICP com escala. Dois fragmentos que cobrem a mesma região
anatômica, além de uma margem de tolerância, não podem ser do mesmo indivíduo.
O MNI é o menor número de grupos sem conflito interno (coloração do grafo de
conflitos). O valor é um limite inferior do número real de indivíduos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import Forensics3DError
from .fracture import sample_surface
from .landmarks import _check
from .reconstruct import align


class Reference:
    """Crânio de referência amostrado em pontos de área aproximadamente igual."""

    def __init__(self, mesh, landmarks: dict[str, np.ndarray], spacing: float = 3.0, seed: int = 1):
        from .surface import area

        self.landmarks = landmarks
        rng = np.random.default_rng(seed)
        total = area(mesh)
        dense, normals, _, _ = sample_surface(mesh, int(np.clip(4 * total / spacing**2, 4000, 200000)), rng)
        self.dense, self.dense_normals, self.dense_tree = dense, normals, cKDTree(dense)
        # Subamostra: aceita pontos sem vizinho aceito de mesma orientação a menos de spacing.
        keep = np.ones(len(dense), bool)
        for i, near in enumerate(self.dense_tree.query_ball_point(dense, spacing)):
            if keep[i]:
                near = np.array(near)
                drop = near[(near > i) & (normals[near] @ normals[i] > 0.5)]
                keep[drop] = False
        self.points, self.normals = dense[keep], normals[keep]
        self.tree = cKDTree(self.points)
        self.patch = total / len(self.points)  # mm² por ponto


@dataclass
class Placed:
    name: str
    scale: float
    residual: float  # mm, mediana da distância ao crânio de referência
    cover: np.ndarray  # pontos da referência cobertos
    core: np.ndarray  # idem, sem a margem da borda
    points: np.ndarray = field(repr=False)
    normals: np.ndarray = field(repr=False)


def pose_leverage(landmarks: np.ndarray, points: np.ndarray) -> float:
    """Maior erro de posição no fragmento por mm de erro em cada landmark.

    Valores altos indicam landmarks poucos, próximos ou quase alinhados.
    """
    c = landmarks - landmarks.mean(axis=0)
    inertia = np.eye(3) * (c**2).sum() - c.T @ c
    inverse = np.linalg.pinv(inertia)
    d = points - landmarks.mean(axis=0)
    # traço de [d]x J [d]x' = |d|² tr(J) - d'Jd
    rotation = (d**2).sum(axis=1) * np.trace(inverse) - np.einsum("ij,jk,ik->i", d, inverse, d)
    return float(np.sqrt((rotation + 3 / len(landmarks)).max()))


def _weighted(source, target, w):
    """Similaridade por mínimos quadrados ponderados, com escala entre 0,85 e 1,15."""
    w = w / w.sum()
    ms, mt = w @ source, w @ target
    a, b = source - ms, target - mt
    u, d, vt = np.linalg.svd((b * w[:, None]).T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (u * sign) @ vt
    s = float(np.clip((d * sign).sum() / (w @ (a**2).sum(axis=1)), 0.85, 1.15))
    return s, r, mt - s * r @ ms


def place(ref: Reference, name: str, mesh, landmarks: dict[str, np.ndarray], margin: float = 10.0, iterations: int = 30, seed: int = 1, surface_weight: float = 1.0,
          max_leverage: float = 3.0) -> Placed:
    """Posiciona o fragmento. Exige três landmarks não colineares em comum com a referência."""
    common = [k for k in landmarks if k in ref.landmarks]
    source = np.array([landmarks[k] for k in common]).reshape(-1, 3)
    target = np.array([ref.landmarks[k] for k in common]).reshape(-1, 3)
    _check(source, "rigid")
    _check(target, "rigid")
    pts, nrm, _, _ = sample_surface(mesh, 3000, np.random.default_rng(seed))
    if (leverage := pose_leverage(source, pts)) > max_leverage:
        raise Forensics3DError(f"posição incerta: cada mm de erro nos landmarks desloca o fragmento em até {leverage:.1f} mm")
    s, r, t = 1.0, *align(source, target)[1:]
    # Os landmarks impedem que o ICP deslize sobre regiões lisas, como a calota.
    for _ in range(iterations if surface_weight > 0 else 0):
        q, qn = s * pts @ r.T + t, nrm @ r.T
        d, j = ref.dense_tree.query(q, distance_upper_bound=15)
        ok = np.isfinite(d)
        ok[ok] &= (ref.dense_normals[j[ok]] * qn[ok]).sum(axis=1) > 0.7
        if ok.sum() < 50:
            break
        ok[ok] = d[ok] <= np.quantile(d[ok], 0.9)
        # Ponto a plano: só a componente normal do deslocamento conta.
        gap = ((ref.dense[j[ok]] - q[ok]) * ref.dense_normals[j[ok]]).sum(axis=1, keepdims=True)
        goal = q[ok] + gap * ref.dense_normals[j[ok]]
        w = np.r_[np.full(len(source), 1 / len(source)), np.full(ok.sum(), surface_weight / ok.sum())]
        s2, r2, t2 = _weighted(np.vstack([source, pts[ok]]), np.vstack([target, goal]), w)
        change = np.abs(s2 * pts @ r2.T + t2 - q).max()
        s, r, t = s2, r2, t2
        if change < 0.02:
            break
    n = int(np.clip(4 * len(ref.points), 5000, 60000))
    pts, nrm, _, _ = sample_surface(mesh, n, np.random.default_rng(seed + 1))
    q, qn = s * pts @ r.T + t, nrm @ r.T
    # Ponto coberto: há superfície do fragmento de mesma orientação, a até 3 mm ao
    # longo da superfície e 8 mm na direção normal. O limite lateral evita que a
    # cobertura avance além da borda real do fragmento.
    d, j = cKDTree(q).query(ref.points, k=30, distance_upper_bound=9)
    agree = np.isfinite(d)
    rows, cols = np.nonzero(agree)
    delta, n_ref = q[j[rows, cols]] - ref.points[rows], ref.normals[rows]
    along = (delta * n_ref).sum(axis=1)
    lateral = np.sqrt(np.maximum((delta**2).sum(axis=1) - along**2, 0))
    agree[rows, cols] = ((qn[j[rows, cols]] * n_ref).sum(axis=1) > 0.6) & (lateral <= 3) & (np.abs(along) <= 8)
    cover = agree.any(axis=1)
    core = cover.copy()
    if margin > 0 and cover.any() and not cover.all():
        for i, near in zip(np.flatnonzero(cover), ref.tree.query_ball_point(ref.points[cover], margin)):
            near = np.array(near)
            same = near[ref.normals[near] @ ref.normals[i] > 0.5]
            core[i] = cover[same].all()
    first = np.where(agree, d, np.inf).min(axis=1)
    return Placed(name, s, float(np.median(first[cover])) if cover.any() else float("nan"), cover, core, q, qn)


def overlap_cm2(ref: Reference, a: Placed, b: Placed) -> float:
    return float((a.core & b.core).sum() * ref.patch / 100)


def conflict_matrix(ref: Reference, placed: list[Placed], min_overlap: float = 3.0, min_share: float = 0.05) -> np.ndarray:
    """Conflito quando a sobreposição, já sem as margens, atinge min_overlap (cm²) e
    min_share da área do menor fragmento. A segunda condição descarta faixas
    estreitas entre fragmentos vizinhos, causadas por diferenças de forma."""
    if not placed:
        return np.zeros((0, 0), bool)
    core = np.array([p.core for p in placed], dtype=np.int64).reshape(len(placed), -1)
    shared = core @ core.T
    size = np.array([p.cover.sum() for p in placed])
    m = (shared * ref.patch / 100 >= min_overlap) & (shared >= min_share * np.minimum.outer(size, size))
    np.fill_diagonal(m, False)
    return m


def max_clique(m: np.ndarray, budget: int = 200000) -> list[int]:
    neighbors = [set(np.flatnonzero(row)) for row in m]
    best: list[int] = []
    left = [budget]

    def expand(current, candidates):
        nonlocal best
        if len(current) > len(best):
            best = current
        order = sorted(candidates, key=lambda v: -len(neighbors[v] & candidates))
        for v in order:
            if len(current) + len(candidates) <= len(best) or left[0] <= 0:
                return
            left[0] -= 1
            expand([*current, v], candidates & neighbors[v])
            candidates = candidates - {v}

    expand([], set(range(len(m))))
    return sorted(int(v) for v in best)


def color(m: np.ndarray, k: int, budget: int = 200000) -> np.ndarray | None:
    """Divide em k grupos sem conflito (DSATUR com retrocesso). None se não achar."""
    n = len(m)
    group = np.full(n, -1)
    left = [budget]

    def step(done, used):
        if done == n:
            return True
        left[0] -= 1
        if left[0] <= 0:
            return False
        free = np.flatnonzero(group < 0)
        blocked = {v: set(group[m[v] & (group >= 0)]) for v in free}
        v = max(free, key=lambda u: (len(blocked[u]), m[u].sum()))
        for g in range(min(used + 1, k)):
            if g not in blocked[v]:
                group[v] = g
                if step(done + 1, max(used, g + 1)):
                    return True
                group[v] = -1
        return False

    return group if step(0, 0) else None


def mni(m: np.ndarray) -> dict:
    n = len(m)
    if n == 0:
        return {"mni": 0, "exato": True, "evidencia": [], "grupos": []}
    clique = max_clique(m)
    for k in range(len(clique), n + 1):
        groups = color(m, k)
        if groups is not None:
            # Sem prova de que k-1 é impossível, o valor seguro é o da clique.
            return {"mni": len(clique) if k > len(clique) else k, "exato": k == len(clique), "limite_superior": k,
                    "evidencia": clique, "grupos": groups.tolist()}
    raise AssertionError("n grupos sempre bastam")


def zone_count(ref: Reference, placed: list[Placed], zones: int = 20, share: float = 0.5) -> int:
    """Contagem tradicional: maior número de fragmentos que preservam ao menos metade de uma mesma zona."""
    centers = [0]
    d = np.linalg.norm(ref.points - ref.points[0], axis=1)
    while len(centers) < zones:
        centers.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(ref.points - ref.points[centers[-1]], axis=1))
    zone = cKDTree(ref.points[centers]).query(ref.points)[1]
    size = np.bincount(zone, minlength=zones)
    count = np.zeros(zones, int)
    for p in placed:
        count += np.bincount(zone[p.cover], minlength=zones) >= share * size
    return max(int(count.max()), 1 if placed else 0)


def mirrored_distance(a: Placed, b: Placed, center_x: float, min_points: int = 100) -> float | None:
    """Distância média (mm) entre a e o espelho de b, para comparar os dois lados.

    Medida descritiva: não entra no MNI, pois o limiar depende da assimetria
    natural da população, que precisa ser medida em indivíduos conhecidos.
    """
    q = b.points.copy()
    q[:, 0] = 2 * center_x - q[:, 0]
    qn = b.normals * [-1, 1, 1]
    r, t = np.eye(3), np.zeros(3)
    tree = cKDTree(a.points)
    mean = None
    for _ in range(20):
        x, xn = q @ r.T + t, qn @ r.T
        d, j = tree.query(x, distance_upper_bound=8)
        ok = np.isfinite(d)
        ok[ok] &= (a.normals[j[ok]] * xn[ok]).sum(axis=1) > 0.7
        if ok.sum() < min_points:
            return None
        mean = float(np.abs(((x[ok] - a.points[j[ok]]) * a.normals[j[ok]]).sum(axis=1)).mean())
        _, r, t = align(q[ok], a.points[j[ok]])
    return mean


def analyse(ref: Reference, fragments, margin: float = 10.0, min_overlap: float = 3.0, min_share: float = 0.05):
    """fragments: iterável de (nome, malha, landmarks). Devolve posicionados e não posicionados."""
    placed, skipped = [], []
    for name, mesh, lm in fragments:
        try:
            placed.append(place(ref, name, mesh, lm, margin))
        except Forensics3DError as error:
            skipped.append((name, str(error)))
    return placed, skipped, conflict_matrix(ref, placed, min_overlap, min_share)
