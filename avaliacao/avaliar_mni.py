"""Mede o erro do MNI em misturas sintéticas com número conhecido de indivíduos.

uv run python avaliacao/avaliar_mni.py cranio.ply --repeats 20 --individuals 1 2 3 5
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from forensics3d import io, mixture, mni

_state = {}


def _start(path, landmarks):
    mesh = mixture.light(io.read_mesh(path))
    lm = mixture.spread_landmarks(mesh, landmarks)
    _state.update(mesh=mesh, lm=lm, ref=mni.Reference(mesh, lm))


def _one(job, variability, pieces):
    n, survival, rep = job
    seed = 900000 + rep * 37 + n * 1000 + int(survival * 10) * 100000
    items = mixture.make_mixture(_state["mesh"], _state["lm"], n, pieces, survival, seed,
                                 size_sd=0.04 * variability, shape_sd=3 * variability)
    placed, skipped, conflicts = mni.analyse(_state["ref"], [i[:3] for i in items])
    owner = {i[0]: i[3] for i in items}
    who = np.array([owner[p.name] for p in placed])
    iu = np.triu_indices(len(who), 1)
    same = (who[:, None] == who[None])[iu]
    return [mni.mni(conflicts)["mni"], mni.zone_count(_state["ref"], placed),
            int(conflicts[iu][same].sum()), int(same.sum()), len(skipped), len(items)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--individuals", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--survival", type=float, nargs="+", default=[1.0, 0.6, 0.3])
    p.add_argument("--pieces", type=int, default=10)
    p.add_argument("--landmarks", type=int, default=80)
    p.add_argument("--variability", type=float, default=1.0, help="multiplica a variação simulada de tamanho e forma")
    a = p.parse_args()
    print("n,sobrevivencia,mni_medio,mni_exato,mni_acima,zonas_medio,zonas_exato,zonas_acima,"
          "conflitos_falsos,pares_mesma_pessoa,nao_posicionados,fragmentos")
    with ProcessPoolExecutor(initializer=_start, initargs=(a.mesh, a.landmarks)) as pool:
        for n in a.individuals:
            for s in a.survival:
                jobs = [(n, s, r) for r in range(a.repeats)]
                x = np.array(list(pool.map(partial(_one, variability=a.variability, pieces=a.pieces), jobs)))
                row = [n, s]
                for c in (0, 1):
                    row += [x[:, c].mean(), (x[:, c] == n).mean(), (x[:, c] > n).mean()]
                print(",".join(f"{v:g}" for v in [*row, *x[:, 2:].sum(0)]), flush=True)


if __name__ == "__main__":
    main()
