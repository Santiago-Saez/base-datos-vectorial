"""Comparativa exhaustividad/latencia: HNSW vs fuerza bruta. 100k vectores, 384 dims.

Dos distribuciones:
  random    - gaussiana i.i.d. (peor caso para HNSW, sin estructura)
  clustered - mezcla de gaussianas (2000 clusters): modela embeddings reales,
              donde las consultas se parecen a algo ya indexado.
"""
import json
import sys
import time
import numpy as np
from vectordb import BruteForceIndex, HNSWIndex

N = 100_000
DIM = 384
K = 10
N_QUERIES = 100

M = 16
EF_CONS = 100
EF_LIST = [10, 50, 100, 200, 500]


def gen_random(n, dim, seed):
    rng = np.random.default_rng(seed)
    xb = rng.standard_normal((n, dim), dtype=np.float32)
    xq = rng.standard_normal((N_QUERIES, dim), dtype=np.float32)
    return xb, xq


def gen_clustered(n, dim, seed, n_clusters=2000, std=0.35):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim), dtype=np.float32)
    labels = rng.integers(0, n_clusters, n)
    xb = (centers[labels] + std * rng.standard_normal((n, dim), dtype=np.float32)).astype(np.float32)
    q_labels = rng.integers(0, n_clusters, N_QUERIES)
    xq = (centers[q_labels] + std * rng.standard_normal((N_QUERIES, dim), dtype=np.float32)).astype(np.float32)
    return xb, xq


def recall_at(truth, pred, k):
    s = 0
    for t, p in zip(truth, pred):
        s += len(set(t.tolist()) & set(p.tolist())) / k
    return s / len(truth)


def run_dataset(name, xb, xq, ef_list):
    print(f"===== dataset {name}: {xb.shape[0]} vectores x {xb.shape[1]} =====", flush=True)
    brute = BruteForceIndex(DIM, "cosine")
    t0 = time.perf_counter(); brute.add(xb); t_add_b = time.perf_counter() - t0
    print(f"Brute add: {t_add_b:.2f}s", flush=True)

    print(f"Construyendo HNSW (M={M}, ef_cons={EF_CONS})...", flush=True)
    hnsw = HNSWIndex(DIM, M=M, ef_construction=EF_CONS, ef_search=max(ef_list), metric="cosine")
    t0 = time.perf_counter()
    CHUNK = 10_000
    for s in range(0, N, CHUNK):
        hnsw.add(xb[s:s + CHUNK])
        print(f"  HNSW {min(s + CHUNK, N)}/{N} ({time.perf_counter()-t0:.1f}s)", flush=True)
    t_add_h = time.perf_counter() - t0
    print(f"HNSW add: {t_add_h:.2f}s", flush=True)
    hnsw.save(f"idx_{name}")
    print(f"Indice guardado en idx_{name}/", flush=True)

    print("Ground truth (brute)...", flush=True)
    gt = []
    t0 = time.perf_counter()
    for q in xq:
        ids, _ = brute.search(q, K)
        gt.append(ids)
    t_b = (time.perf_counter() - t0) / len(xq)
    print(f"Brute query: {t_b*1000:.2f} ms/query", flush=True)

    rows = [("brute (exacta)", t_b * 1000, 1 / t_b, 1.0, t_add_b)]
    for ef in ef_list:
        t0 = time.perf_counter()
        preds = [hnsw.search(q, K, ef=ef)[0] for q in xq]
        t_h = (time.perf_counter() - t0) / len(xq)
        rec = recall_at(gt, preds, K)
        rows.append((f"HNSW ef={ef}", t_h * 1000, 1 / t_h, rec, t_add_h))
        print(f"ef={ef}: {t_h*1000:.2f} ms/query, recall@{K}={rec:.4f}", flush=True)

    print(f"\n| método ({name}) | latencia media (ms/query) | QPS | recall@{K} vs brute | build (s) |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]:.2f} | {r[2]:.1f} | {r[3]:.4f} | {r[4]:.1f} |")
    with open(f"benchmark_{name}.json", "w") as f:
        json.dump([{"metodo": r[0], "latencia_ms": r[1], "qps": r[2],
                    "recall": r[3], "build_s": r[4]} for r in rows], f, indent=2)
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if which in ("all", "random"):
        xb, xq = gen_random(N, DIM, seed=0)
        out["random"] = run_dataset("random", xb, xq, EF_LIST + [1000])
        del xb, xq
    if which in ("all", "clustered"):
        xb, xq = gen_clustered(N, DIM, seed=7)
        out["clustered"] = run_dataset("clustered", xb, xq, EF_LIST)
        del xb, xq


if __name__ == "__main__":
    main()
