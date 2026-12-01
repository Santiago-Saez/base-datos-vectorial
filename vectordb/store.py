"""VectorDB: vectores + metadatos + backend brute/HNSW + filtros + persistencia."""
import json
import os
import pickle

import numpy as np

from .brute import BruteForceIndex
from .hnsw import HNSWIndex


def matches(meta: dict, filt: dict) -> bool:
    for k, v in filt.items():
        if isinstance(v, dict):
            for op, ov in v.items():
                mv = meta.get(k)
                if op == "$eq" and not (mv == ov):
                    return False
                elif op == "$ne" and not (mv != ov):
                    return False
                elif op == "$in" and not (mv in ov):
                    return False
                elif op == "$nin" and not (mv not in ov):
                    return False
                elif op == "$gt" and not (mv is not None and mv > ov):
                    return False
                elif op == "$gte" and not (mv is not None and mv >= ov):
                    return False
                elif op == "$lt" and not (mv is not None and mv < ov):
                    return False
                elif op == "$lte" and not (mv is not None and mv <= ov):
                    return False
                elif op not in ("$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"):
                    raise ValueError(f"operador desconocido: {op}")
        else:
            if meta.get(k) != v:
                return False
    return True


class VectorDB:
    def __init__(self, dim: int, backend: str = "hnsw", metric: str = "cosine",
                 M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        assert backend in ("brute", "hnsw")
        self.dim = dim
        self.backend = backend
        self.metric = metric
        if backend == "brute":
            self.index = BruteForceIndex(dim, metric)
        else:
            self.index = HNSWIndex(dim, M, ef_construction, ef_search, metric)
        self.metadatas: list[dict] = []

    def __len__(self):
        return len(self.metadatas)

    def add(self, vectors: np.ndarray, metadatas: list[dict] | None = None):
        vectors = np.asarray(vectors, dtype=np.float32)
        n = vectors.shape[0]
        metas = metadatas if metadatas is not None else [{}] * n
        assert len(metas) == n
        self.index.add(vectors)
        self.metadatas.extend(dict(m) for m in metas)

    def _allowed_ids(self, filt: dict | None):
        if not filt:
            return None
        return {i for i, m in enumerate(self.metadatas) if matches(m, filt)}

    def search(self, query: np.ndarray, k: int = 10, filter: dict | None = None,
               ef: int | None = None):
        allowed = self._allowed_ids(filter)
        if allowed is not None and len(allowed) == 0:
            return [], [], []
        if self.backend == "brute":
            cand = sorted(allowed) if allowed is not None else None
            ids, dists = self.index.search(query, k, candidate_ids=cand)
        else:
            ids, dists = self.index.search(query, k, ef=ef, allowed=allowed)
            # HNSW con filtro puede devolver < k si ef pequeño; reintenta con ef mayor
            if allowed is not None and len(ids) < k:
                ids, dists = self.index.search(query, k, ef=max(self.index.ef_search * 4, k * 4), allowed=allowed)
        ids = [int(i) for i in ids]
        return ids, [float(d) for d in dists], [self.metadatas[i] for i in ids]

    # ---------- persistencia + carga incremental ----------
    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.index.save(f"{path}/index")
        with open(f"{path}/metadatas.pkl", "wb") as f:
            pickle.dump(self.metadatas, f)
        with open(f"{path}/db.json", "w") as f:
            json.dump({"dim": self.dim, "backend": self.backend, "metric": self.metric,
                       "M": getattr(self.index, "M", None),
                       "ef_construction": getattr(self.index, "ef_construction", None),
                       "ef_search": getattr(self.index, "ef_search", None)}, f)

    @classmethod
    def load(cls, path: str):
        with open(f"{path}/db.json") as f:
            cfg = json.load(f)
        db = cls(cfg["dim"], cfg["backend"], cfg["metric"],
                 M=cfg.get("M") or 16,
                 ef_construction=cfg.get("ef_construction") or 200,
                 ef_search=cfg.get("ef_search") or 50)
        if cfg["backend"] == "hnsw":
            db.index = HNSWIndex.load(f"{path}/index")
        else:
            db.index = BruteForceIndex.load(f"{path}/index")
        with open(f"{path}/metadatas.pkl", "rb") as f:
            db.metadatas = pickle.load(f)
        return db
