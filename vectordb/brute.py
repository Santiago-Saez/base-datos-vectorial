"""Búsqueda exacta por fuerza bruta (numpy vectorizado)."""
import numpy as np
from .distance import batch_euclidean, batch_cosine_from_normalized


class BruteForceIndex:
    def __init__(self, dim: int, metric: str = "cosine"):
        assert metric in ("cosine", "euclidean")
        self.dim = dim
        self.metric = metric
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._vectors_n = np.zeros((0, dim), dtype=np.float32)  # normalizados (coseno)

    def __len__(self):
        return self._vectors.shape[0]

    def add(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        assert vectors.ndim == 2 and vectors.shape[1] == self.dim
        self._vectors = np.vstack([self._vectors, vectors]) if len(self) else vectors.copy()
        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vn = (vectors / norms).astype(np.float32)
            self._vectors_n = np.vstack([self._vectors_n, vn]) if self._vectors_n.shape[0] else vn

    def search(self, query: np.ndarray, k: int = 10, candidate_ids=None):
        """Devuelve (ids, distancias) ordenados por distancia ascendente."""
        query = np.asarray(query, dtype=np.float32)
        n = len(self)
        if n == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        k = min(k, n if candidate_ids is None else len(candidate_ids))

        if candidate_ids is not None:
            candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
            mat = self._vectors[candidate_ids]
            if self.metric == "cosine":
                qn = query / (np.linalg.norm(query) or 1.0)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                mat_n = mat / norms
                dists = batch_cosine_from_normalized(qn.astype(np.float32), mat_n.astype(np.float32))
            else:
                dists = batch_euclidean(query, mat)
            order = np.argpartition(dists, k - 1)[:k]
            order = order[np.argsort(dists[order])]
            return candidate_ids[order], dists[order].astype(np.float32)

        if self.metric == "cosine":
            qn = query / (np.linalg.norm(query) or 1.0)
            dists = batch_cosine_from_normalized(qn.astype(np.float32), self._vectors_n)
        else:
            dists = batch_euclidean(query, self._vectors)
        if k == n:
            order = np.argsort(dists)
        else:
            order = np.argpartition(dists, k - 1)[:k]
            order = order[np.argsort(dists[order])]
        return order.astype(np.int64), dists[order].astype(np.float32)

    # ---------- persistencia ----------
    def save(self, path: str):
        import os
        os.makedirs(path, exist_ok=True)
        np.save(f"{path}/vectors.npy", self._vectors)
        import json
        with open(f"{path}/config.json", "w") as f:
            json.dump({"dim": self.dim, "metric": self.metric}, f)

    @classmethod
    def load(cls, path: str):
        import json
        with open(f"{path}/config.json") as f:
            cfg = json.load(f)
        obj = cls(cfg["dim"], cfg["metric"])
        obj.add(np.load(f"{path}/vectors.npy"))
        return obj
