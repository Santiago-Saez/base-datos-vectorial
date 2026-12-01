"""Índice HNSW implementado a mano (sin dependencias externas salvo numpy).

Referencia algorítmica: Malkov & Yashunin 2016 ("Hierarchical Navigable Small World").
Parámetros configurables: M, ef_construction, ef_search, metric.

Características:
- Nivel aleatorio con distribución exponencial: floor(-ln(U) * level_mult), level_mult = 1/ln(M).
- Mmax = M por capa superior, Mmax0 = 2*M en capa 0.
- Búsqueda codiciosa por capa + beam search con heap en capa 0.
- Heurística de selección de vecinos (diversidad) como en el paper.
- Soporta borrado lógico no; soporta inserción incremental y persistencia.
- Soporta búsqueda con filtro de metadatos (filter_fn o set de ids válidos):
  se atraviesa el grafo sin filtrar pero solo se recogen candidatos válidos.
"""
import heapq
import math
import pickle
import random

import numpy as np


class HNSWIndex:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50, metric: str = "cosine", seed: int = 42):
        assert metric in ("cosine", "euclidean")
        assert M >= 2
        self.dim = dim
        self.M = M
        self.Mmax = M
        self.Mmax0 = M * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.metric = metric
        self.level_mult = 1.0 / math.log(M)
        self._rng = random.Random(seed)

        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._vectors_n = np.zeros((0, dim), dtype=np.float32)
        self._levels = []          # nivel máximo de cada nodo
        self._graph = []           # _graph[i][l] = lista de vecinos en capa l
        self.entry_point = -1
        self.max_layer = -1

    def __len__(self):
        return self._vectors.shape[0]

    # ---------- distancias ----------
    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.metric == "cosine":
            # vectores pre-normalizados
            return float(1.0 - np.dot(a, b))
        return float(np.linalg.norm(a - b))

    def _dist_batch(self, q: np.ndarray, ids, mat: np.ndarray) -> np.ndarray:
        """Distancias de q a mat[ids], vectorizadas en una sola operación."""
        sub = mat[ids]
        if self.metric == "cosine":
            return 1.0 - (sub @ q)
        diff = sub - q
        return np.sqrt(np.einsum("ij,ij->i", diff, diff))

    def _prep(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        if self.metric == "cosine":
            n = float(np.linalg.norm(v))
            if n > 0:
                v = (v / n).astype(np.float32)
        return v

    def _random_level(self) -> int:
        u = self._rng.random()
        # evitar log(0)
        if u < 1e-12:
            u = 1e-12
        return int(math.floor(-math.log(u) * self.level_mult))

    # ---------- inserción ----------
    def add(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.size == 0:
            return
        if vectors.ndim == 1:
            self.add_one(vectors)
            return
        # lote: pre-asigna matriz (evita O(N^2) del vstack por inserción)
        self.add_batch(vectors)

    def add_one(self, vector: np.ndarray) -> int:
        q = self._prep(vector)
        idx = len(self)
        level = self._random_level()

        # amplía matrices
        if idx == 0:
            self._vectors = q.reshape(1, -1)
            self._vectors_n = q.reshape(1, -1) if self.metric == "cosine" else np.zeros((1, self.dim), dtype=np.float32)
        else:
            self._vectors = np.vstack([self._vectors, q]) if False else self._append_row(self._vectors, q)
            if self.metric == "cosine":
                self._vectors_n = self._append_row(self._vectors_n, q)
        self._levels.append(level)
        self._graph.append([[] for _ in range(level + 1)])

        if self.entry_point == -1:
            self.entry_point = idx
            self.max_layer = level
            return idx

        cur = self.entry_point
        # 1) descenso codicioso desde capa superior hasta level+1
        mat = self._vectors_n if self.metric == "cosine" else self._vectors
        for lc in range(self.max_layer, level, -1):
            cur = self._greedy_descend(q, cur, lc, mat)

        # 2) inserción en capas [min(level, max_layer) ... 0]
        for lc in range(min(level, self.max_layer), -1, -1):
            ef = self.ef_construction
            candidates = self._search_layer(q, cur, ef, lc, mat)
            m = self.Mmax0 if lc == 0 else self.Mmax
            neighbors = self._select_neighbors(q, candidates, m, lc, mat)
            # conexiones bidireccionales
            self._graph[idx][lc] = neighbors
            for nb in neighbors:
                # asegura capacidad del vecino en esa capa (los vecinos siempre tienen capa >= lc
                # porque fueron alcanzables... en la práctica sí; si no, se extiende)
                while len(self._graph[nb]) <= lc:
                    self._graph[nb].append([])
                self._graph[nb][lc].append(idx)
                # prune si excede
                limit = self.Mmax0 if lc == 0 else self.Mmax
                if len(self._graph[nb][lc]) > limit:
                    self._graph[nb][lc] = self._prune(nb, self._graph[nb][lc], lc, mat, limit)
            # el entry para la siguiente capa inferior: el más cercano
            if candidates:
                cur = min(candidates, key=lambda t: t[0])[1]

        if level > self.max_layer:
            self.entry_point = idx
            self.max_layer = level
        return idx

    @staticmethod
    def _append_row(mat: np.ndarray, row: np.ndarray) -> np.ndarray:
        # append amortizado: vstack es O(n) pero simple; para 100k x 384 es aceptable
        # (~150MB copiados por inserción sería O(n^2)!). Para evitarlo, sobre-asignamos.
        # Hacemos crecimiento por bloques aquí fuera: este método no se usa en bucle caliente
        # porque add() llama a add_one; lo optimizamos con lista interna si es grande.
        return np.vstack([mat, row.reshape(1, -1)])

    # NOTE: el vstack por inserción es O(N^2) en memoria movida (100k inserciones = inviable).
    # Por eso add() en lote usa pre-asignación. Redefinimos add() para ello.
    def add_batch(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        prepped = np.stack([self._prep(v) for v in vectors]).astype(np.float32)
        # pre-asigna espacio contiguo de una vez
        old_n = len(self)
        new_n = old_n + len(prepped)
        mat = np.zeros((new_n, self.dim), dtype=np.float32)
        if old_n:
            mat[:old_n] = self._vectors if self.metric == "euclidean" else self._vectors_n
        mat[old_n:] = prepped
        if self.metric == "cosine":
            self._vectors_n = mat
            # guarda también copia sin normalizar aproximada (para persistencia simple guardamos normalizados)
            if self._vectors.shape[0] != new_n:
                v2 = np.zeros((new_n, self.dim), dtype=np.float32)
                if old_n:
                    v2[:old_n] = self._vectors
                v2[old_n:] = vectors.astype(np.float32)
                self._vectors = v2
        else:
            self._vectors = mat
        # inserta nodo a nodo en el grafo (solo grafo es incremental, la matriz ya está lista)
        # truco: añadimos filas fantasma y las rellenamos; _append_row no se usa aquí.
        # Para reutilizar add_one sin duplicar memoria, insertamos niveles/grafo manualmente:
        for j, q in enumerate(prepped):
            idx = old_n + j
            level = self._random_level()
            self._levels.append(level)
            self._graph.append([[] for _ in range(level + 1)])
            if self.entry_point == -1:
                self.entry_point = idx
                self.max_layer = level
                continue
            mat_ref = self._vectors_n if self.metric == "cosine" else self._vectors
            cur = self.entry_point
            for lc in range(self.max_layer, level, -1):
                cur = self._greedy_descend(q, cur, lc, mat_ref)
            for lc in range(min(level, self.max_layer), -1, -1):
                candidates = self._search_layer(q, cur, self.ef_construction, lc, mat_ref)
                m = self.Mmax0 if lc == 0 else self.Mmax
                neighbors = self._select_neighbors(q, candidates, m, lc, mat_ref)
                self._graph[idx][lc] = neighbors
                for nb in neighbors:
                    while len(self._graph[nb]) <= lc:
                        self._graph[nb].append([])
                    self._graph[nb][lc].append(idx)
                    limit = self.Mmax0 if lc == 0 else self.Mmax
                    if len(self._graph[nb][lc]) > limit:
                        self._graph[nb][lc] = self._prune(nb, self._graph[nb][lc], lc, mat_ref, limit)
                if candidates:
                    cur = min(candidates, key=lambda t: t[0])[1]
            if level > self.max_layer:
                self.entry_point = idx
                self.max_layer = level

    # ---------- búsqueda ----------
    def _greedy_descend(self, q, cur, layer, mat):
        cur_d = self._dist(q, mat[cur])
        while True:
            adj = self._graph[cur][layer] if layer < len(self._graph[cur]) else []
            if not adj:
                return cur
            nds = self._dist_batch(q, adj, mat)
            j = int(np.argmin(nds))
            if float(nds[j]) < cur_d:
                cur_d = float(nds[j])
                cur = adj[j]
            else:
                return cur

    def _search_layer(self, q, entry, ef, layer, mat, allowed=None):
        """Beam search en una capa. Devuelve lista [(dist, id)]. Si allowed!=None,
        solo esos ids entran en resultados, pero se atraviesa todo el grafo."""
        visited = {entry}
        # candidates: min-heap por distancia; results: max-heap (neg) de tamaño ef
        d0 = self._dist(q, mat[entry])
        cand = [(d0, entry)]
        heapq.heapify(cand)
        if allowed is None or entry in allowed:
            results = [(-d0, entry)]
        else:
            results = []
        heapq.heapify(results)
        while cand:
            d, node = heapq.heappop(cand)
            if results and d > -results[0][0]:
                break
            adj = self._graph[node][layer] if layer < len(self._graph[node]) else []
            fresh = [nb for nb in adj if nb not in visited]
            if not fresh:
                continue
            for nb in fresh:
                visited.add(nb)
            nds = self._dist_batch(q, fresh, mat)
            for nb, nd in zip(fresh, nds):
                nd = float(nd)
                if allowed is not None and nb not in allowed:
                    # se expande pero no se recoge
                    heapq.heappush(cand, (nd, nb))
                    continue
                if len(results) < ef:
                    heapq.heappush(cand, (nd, nb))
                    heapq.heappush(results, (-nd, nb))
                elif nd < -results[0][0]:
                    heapq.heappush(cand, (nd, nb))
                    heapq.heapreplace(results, (-nd, nb))
                else:
                    # Fiel al paper (SearchLayer): todo nodo visitado entra al
                    # haz de candidatos; el corte lo pone results (top-ef).
                    heapq.heappush(cand, (nd, nb))
        return [(-d, i) for d, i in results]

    def _select_neighbors(self, q, candidates, m, layer, mat):
        """Heurística del paper: ordena por distancia y elige con diversidad.

        Una sola matriz de distancias por parejas por llamada (en lugar de un
        matmul por cada par), y selección codiciosa sobre la matriz.
        """
        if len(candidates) <= m:
            return [i for _, i in sorted(candidates)]
        candidates = sorted(candidates)
        C = len(candidates)
        ids = [i for _, i in candidates]
        ds = np.array([d for d, _ in candidates], dtype=np.float32)
        V = mat[ids]
        if self.metric == "cosine":
            P = 1.0 - (V @ V.T)
        else:
            n2 = np.einsum("ij,ij->i", V, V)
            P = n2[:, None] + n2[None, :] - 2.0 * (V @ V.T)
            np.maximum(P, 0.0, out=P)
            np.sqrt(P, out=P)
        np.fill_diagonal(P, np.inf)
        selected = []
        sel: list = []
        for pos in range(C):
            if sel and float(P[pos, sel].min()) < float(ds[pos]):
                continue
            selected.append(ids[pos])
            sel.append(pos)
            if len(selected) >= m:
                break
        if len(selected) < m:  # rellena con los más cercanos
            picked = set(selected)
            for _, idx in candidates:
                if idx not in picked:
                    selected.append(idx)
                    picked.add(idx)
                if len(selected) >= m:
                    break
        return selected

    def _prune(self, node, neighbors, layer, mat, m):
        # Poda con la heurística de diversidad del paper (igual que
        # _select_neighbors): conserva vecinos que apuntan en direcciones
        # distintas en lugar de solo los más cercanos. La versión por matriz
        # por parejas lo hace en una sola pasada vectorizada.
        if len(neighbors) <= m:
            return list(neighbors)
        ds = self._dist_batch(mat[node], list(neighbors), mat)
        cand = sorted(zip((float(d) for d in ds), neighbors))
        return self._select_neighbors(mat[node], cand, m, layer, mat)

    def search(self, query: np.ndarray, k: int = 10, ef: int | None = None, allowed=None):
        n = len(self)
        if n == 0 or self.entry_point == -1:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        q = self._prep(np.asarray(query, dtype=np.float32))
        mat = self._vectors_n if self.metric == "cosine" else self._vectors
        ef = ef or self.ef_search
        ef = max(ef, k)
        cur = self.entry_point
        for lc in range(self.max_layer, 0, -1):
            cur = self._greedy_descend(q, cur, lc, mat)
        candidates = self._search_layer(q, cur, ef, 0, mat, allowed=allowed)
        candidates.sort()
        top = candidates[:k]
        ids = np.array([i for _, i in top], dtype=np.int64)
        dists = np.array([d for d, _ in top], dtype=np.float32)
        return ids, dists

    # ---------- persistencia ----------
    def save(self, path: str):
        import os
        os.makedirs(path, exist_ok=True)
        np.save(f"{path}/vectors.npy", self._vectors)
        np.save(f"{path}/vectors_n.npy", self._vectors_n)
        with open(f"{path}/graph.pkl", "wb") as f:
            pickle.dump({"levels": self._levels, "graph": self._graph,
                         "entry_point": self.entry_point, "max_layer": self.max_layer}, f)
        import json
        with open(f"{path}/config.json", "w") as f:
            json.dump({"dim": self.dim, "M": self.M, "ef_construction": self.ef_construction,
                       "ef_search": self.ef_search, "metric": self.metric}, f)

    @classmethod
    def load(cls, path: str):
        import json
        with open(f"{path}/config.json") as f:
            cfg = json.load(f)
        obj = cls(cfg["dim"], cfg["M"], cfg["ef_construction"], cfg["ef_search"], cfg["metric"])
        obj._vectors = np.load(f"{path}/vectors.npy")
        obj._vectors_n = np.load(f"{path}/vectors_n.npy")
        with open(f"{path}/graph.pkl", "rb") as f:
            g = pickle.load(f)
        obj._levels = g["levels"]
        obj._graph = g["graph"]
        obj.entry_point = g["entry_point"]
        obj.max_layer = g["max_layer"]
        return obj
