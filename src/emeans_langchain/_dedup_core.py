"""Leader-rule near-duplicate detection over clustered unit vectors (pure NumPy, FP32).

Rows are visited in keep order. A row is dropped when its best cosine similarity to an
earlier kept row (or to a reference row, which counts as earlier than every input row) in
one of its probe clusters is at least ``threshold``; that kept row absorbs it. Only rows that
are kept can absorb, so every drop is backed by an FP32 similarity >= threshold. A
near-duplicate in a cluster that was not probed is missed (kept), never wrongly dropped.

Memory is bounded: similarities are computed block by block against tiles of kept rows,
never as an N x N matrix.
"""

from __future__ import annotations

import numpy as np

TOL = 1e-6
KEPT = -1
"""``absorber`` value of a kept row. Values >= 0 are input rows; values <= -2 encode reference row ``-(v + 2)``."""


def encode_ref(r: np.ndarray | int) -> np.ndarray | int:
    return -(np.asarray(r) + 2) if isinstance(r, np.ndarray) else -(r + 2)


def decode_ref(v: int) -> int:
    return -v - 2


class _Kept:
    """Growable per-cluster matrix of kept vectors and their absorber codes."""

    __slots__ = ("codes", "count", "mat")

    def __init__(self, d: int, capacity: int = 16) -> None:
        self.mat = np.empty((capacity, d), dtype=np.float32)
        self.codes = np.empty(capacity, dtype=np.int64)
        self.count = 0

    def extend(self, rows: np.ndarray, codes: np.ndarray) -> None:
        need = self.count + len(rows)
        if need > len(self.mat):
            cap = max(need, 2 * len(self.mat))
            mat = np.empty((cap, self.mat.shape[1]), dtype=np.float32)
            mat[: self.count] = self.mat[: self.count]
            new_codes = np.empty(cap, dtype=np.int64)
            new_codes[: self.count] = self.codes[: self.count]
            self.mat, self.codes = mat, new_codes
        self.mat[self.count : need] = rows
        self.codes[self.count : need] = codes
        self.count = need

    def best(self, rows: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
        """Best similarity and absorber code of each row against kept vectors, tile by tile."""
        best = np.full(len(rows), -np.inf, dtype=np.float32)
        code = np.full(len(rows), KEPT, dtype=np.int64)
        for t0 in range(0, self.count, tile):
            t1 = min(self.count, t0 + tile)
            sims = rows @ self.mat[t0:t1].T
            arg = sims.argmax(axis=1)
            val = sims[np.arange(len(rows)), arg]
            better = val > best
            best[better] = val[better]
            code[better] = self.codes[t0:t1][arg[better]]
        return best, code


def _seed_reference(kept: dict[int, _Kept], d: int, ref_x: np.ndarray | None, ref_labels: np.ndarray | None) -> None:
    if ref_x is None or ref_labels is None or len(ref_x) == 0:
        return
    order = np.argsort(ref_labels, kind="stable")
    labels = ref_labels[order]
    bounds = np.flatnonzero(np.diff(labels)) + 1
    for group in np.split(order, bounds):
        c = int(ref_labels[group[0]])
        kept.setdefault(c, _Kept(d, max(16, len(group)))).extend(ref_x[group], np.asarray(encode_ref(group)))


def leader_dedup(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    threshold: float,
    *,
    ref_x: np.ndarray | None = None,
    ref_labels: np.ndarray | None = None,
    block: int = 1024,
    tile: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(absorber, score)`` for every row of ``x``.

    Args:
        x: Unit-norm FP32 rows, shape ``(n, d)``.
        order: Keep order, a permutation of ``range(n)``: earlier rows win.
        probes: ``(n, p)`` cluster ids; column 0 is the row's own cluster (where it is stored
            when kept), the others are extra clusters searched for an absorber.
        threshold: Cosine similarity at or above which a row is a duplicate.
        ref_x: Optional unit-norm reference rows (already indexed), earlier than every row.
        ref_labels: Own cluster of each reference row.
        block: Rows processed together. Peak extra memory is about ``block * (block + tile)`` floats.
        tile: Kept rows compared per matrix product.
    """
    n, d = x.shape
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    if n == 0:
        return absorber, score
    cut = np.float32(threshold - TOL)
    kept: dict[int, _Kept] = {}
    _seed_reference(kept, d, ref_x, ref_labels)
    if probes.shape[1] == 1:
        _by_cluster(x, order, probes[:, 0], cut, kept, absorber, score, block, tile)
    else:
        _by_row(x, order, probes, cut, kept, absorber, score)
    np.clip(score, -1.0, 1.0, out=score)
    return absorber, score


def _by_cluster(
    x: np.ndarray,
    order: np.ndarray,
    own: np.ndarray,
    cut: np.float32,
    kept: dict[int, _Kept],
    absorber: np.ndarray,
    score: np.ndarray,
    block: int,
    tile: int,
) -> None:
    """One probe per row: clusters are independent, so process each one with blocked products."""
    d = x.shape[1]
    labels = own[order]
    grouped = np.argsort(labels, kind="stable")  # keep order preserved inside each cluster
    bounds = np.flatnonzero(np.diff(labels[grouped])) + 1
    for group in np.split(grouped, bounds):
        if len(group) == 0:
            continue
        rows_idx = order[group]
        c = int(own[rows_idx[0]])
        store = kept.setdefault(c, _Kept(d, min(len(rows_idx), 1024)))
        for b0 in range(0, len(rows_idx), block):
            idx = rows_idx[b0 : b0 + block]
            blk = x[idx]
            best, code = (
                store.best(blk, tile)
                if store.count
                else (
                    np.full(len(idx), -np.inf, dtype=np.float32),
                    np.full(len(idx), KEPT, dtype=np.int64),
                )
            )
            dup = best >= cut
            absorber[idx[dup]] = code[dup]
            score[idx[dup]] = best[dup]
            rest = np.flatnonzero(~dup)
            if len(rest) == 0:
                continue
            gram = blk[rest] @ blk[rest].T
            local: list[int] = []
            for r in range(len(rest)):
                j = int(idx[rest[r]])
                b_sim, b_code = float(best[rest[r]]), int(code[rest[r]])
                if local:
                    sims = gram[r, local]
                    a = int(sims.argmax())
                    if sims[a] > b_sim:
                        b_sim, b_code = float(sims[a]), int(idx[rest[local[a]]])
                if b_sim >= cut:
                    absorber[j], score[j] = b_code, b_sim
                else:
                    local.append(r)
            if local:
                keep_rows = idx[rest[local]]
                store.extend(x[keep_rows], keep_rows)


def _by_row(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    cut: np.float32,
    kept: dict[int, _Kept],
    absorber: np.ndarray,
    score: np.ndarray,
) -> None:
    """Several probes per row: rows are visited one by one in keep order."""
    d = x.shape[1]
    for j in order:
        j = int(j)
        row = x[j]
        b_sim, b_code = -np.inf, KEPT
        for c in probes[j]:
            store = kept.get(int(c))
            if store is None or store.count == 0:
                continue
            sims = store.mat[: store.count] @ row
            a = int(sims.argmax())
            if sims[a] > b_sim:
                b_sim, b_code = float(sims[a]), int(store.codes[a])
        if b_sim >= cut:
            absorber[j], score[j] = b_code, b_sim
        else:
            own = int(probes[j, 0])
            kept.setdefault(own, _Kept(d)).extend(row[None, :], np.array([j]))


def exact_leader_dedup(
    x: np.ndarray, order: np.ndarray, threshold: float, block: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation without blocking (every row compared with every earlier kept row)."""
    probes = np.zeros((len(x), 1), dtype=np.int64)
    return leader_dedup(x, order, probes, threshold, block=block)
