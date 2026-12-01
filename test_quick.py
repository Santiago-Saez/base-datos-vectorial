import numpy as np
from vectordb import VectorDB

rng = np.random.default_rng(0)
xb = rng.standard_normal((2000, 64), dtype=np.float32)
metas = [{"cat": "a" if i % 2 == 0 else "b", "price": int(i % 100)} for i in range(2000)]

for backend in ("brute", "hnsw"):
    db = VectorDB(64, backend=backend, M=16, ef_construction=100, ef_search=50)
    db.add(xb, metas)
    q = rng.standard_normal(64, dtype=np.float32)
    ids, d, m = db.search(q, k=5)
    assert len(ids) == 5
    ids2, d2, m2 = db.search(q, k=5, filter={"cat": "a"})
    assert all(x["cat"] == "a" for x in m2) and len(ids2) == 5, backend
    ids3, d3, m3 = db.search(q, k=5, filter={"price": {"$gte": 90}})
    assert all(x["price"] >= 90 for x in m3), backend
    db.save(f"/tmp/opencode/vdb_{backend}")
    db2 = VectorDB.load(f"/tmp/opencode/vdb_{backend}")
    assert len(db2) == 2000
    db2.add(rng.standard_normal((10, 64), dtype=np.float32), [{"cat": "a", "price": 1}] * 10)  # carga incremental
    assert len(db2) == 2010
    ids4, _, _ = db2.search(q, k=5)
    assert len(ids4) == 5
    print(backend, "OK")
print("Todos los tests OK")
