# Base de datos vectorial desde cero

Implementación propia en Python + numpy, sin FAISS ni dependencias de ANN.

## Estructura

```
vectordb/
  distance.py  # distancia euclídea y coseno (batch vectorizado)
  brute.py     # índice exacto por fuerza bruta
  hnsw.py      # índice HNSW implementado a mano
  store.py     # VectorDB: vectores + metadatos + filtros + persistencia
benchmark.py   # comparativa HNSW vs fuerza bruta (100k vectores, 384 dims)
test_quick.py  # sanity checks: filtros, persistencia, carga incremental
```

## 1. Fuerza bruta

`BruteForceIndex(dim, metric="cosine"|"euclidean")` guarda la matriz completa y
responde cada consulta con producto matriz-vector + `argpartition`:

- coseno: vectores pre-normalizados, `dist = 1 - q·x` (un solo GEMV por consulta).
- euclídea: `||q−x||` vía `||q||² + ||x||² − 2q·x` sin materializar la matriz de diferencias.

Complejidad por consulta: **O(N·d)**. Es el ground truth (recall = 1.0).

## 2. HNSW a mano

`HNSWIndex(dim, M=16, ef_construction=200, ef_search=50, metric=...)`:

- Nivel aleatorio por nodo: `floor(−ln(U) / ln(M))`.
- Descenso codicioso por capas superiores + beam search con heaps en la capa 0.
- Heurística de selección de vecinos del paper (diversidad: un candidato se
  acepta solo si está más cerca de la consulta que de los ya elegidos),
  con `Mmax = M` en capas altas y `Mmax0 = 2·M` en la capa base.
- Inserción en lote (`add_batch`) con pre-asignación de la matriz para que
  construir 100k vectores no sea cuadrático en memoria movida.
- `ef` (tamaño del haz de búsqueda) configurable por consulta: a mayor `ef`,
  mayor recall a costa de latencia.

## 3. Persistencia y carga incremental

- `HNSWIndex.save/load(path)`: `vectors.npy` + `vectors_n.npy` + `graph.pkl`
  (niveles, listas de adyacencia por capa, punto de entrada) + `config.json`.
- `VectorDB.save/load(path)`: índice + `metadatas.pkl` + `db.json`.
- Al cargar, el grafo y el punto de entrada se restauran tal cual, así que
  `add()` sigue insertando incrementalmente sobre el índice existente
  (verificado en `test_quick.py`: guardar → cargar → añadir 10 vectores → buscar).

## 4. Filtros por metadatos

`VectorDB.search(query, k, filter={...})` con operadores `$eq $ne $in $nin
$gt $gte $lt $lte`, p. ej. `{"cat": "libros", "price": {"$gte": 20}}`:

- Fuerza bruta: restringe la matriz a los ids que pasan el filtro (pre-filtrado exacto).
- HNSW: el beam search atraviesa todo el grafo (para no romper la
  conectividad) pero solo recoge candidatos que pasan el filtro; si con el
  `ef` inicial salen menos de `k`, reintenta con `ef` ampliado.

## Benchmark: 100k vectores × 384 dims

`python3 benchmark.py` — construye ambos índices, calcula el ground truth con
fuerza bruta sobre 100 consultas y mide latencia media y `recall@10` de HNSW
con varios `ef`. Resultados (ver tabla en `benchmark_result.json`):

## Benchmark: 100k vectores × 384 dims

`python3 benchmark.py all` — construye ambos índices (HNSW con `M=16`,
`ef_construction=100`), calcula el ground truth con fuerza bruta sobre 100
consultas y mide latencia media y `recall@10` de HNSW barriendo `ef`.
Dos distribuciones: `random` (gaussiana i.i.d., peor caso sin estructura) y
`clustered` (mezcla de 2000 gaussianas, como embeddings reales).

<!--RESULTS-->
**Datos aleatorios** (peor caso: sin estructura que el grafo pueda explotar):

| método (random) | latencia media (ms/query) | QPS | recall@10 vs brute | build (s) |
|---|---|---|---|---|
| brute (exacta) | 11.24 | 89.0 | 1.0000 | 0.4 |
| HNSW ef=10 | 0.93 | 1074.8 | 0.0190 | 1776.5 |
| HNSW ef=50 | 2.82 | 354.8 | 0.0610 | 1776.5 |
| HNSW ef=100 | 5.29 | 189.1 | 0.1280 | 1776.5 |
| HNSW ef=200 | 10.07 | 99.3 | 0.2210 | 1776.5 |
| HNSW ef=500 | 23.82 | 42.0 | 0.4410 | 1776.5 |
| HNSW ef=1000 | 45.56 | 21.9 | 0.6520 | 1776.5 |

**Datos con clústeres** (caso realista: consultas parecidas a lo indexado):

| método (clustered) | latencia media (ms/query) | QPS | recall@10 vs brute | build (s) |
|---|---|---|---|---|
| brute (exacta) | 9.97 | 100.3 | 1.0000 | 0.1 |
| HNSW ef=10 | 0.54 | 1837.7 | 0.9400 | 1479.5 |
| HNSW ef=50 | 1.27 | 788.3 | 1.0000 | 1479.5 |
| HNSW ef=100 | 2.21 | 451.5 | 1.0000 | 1479.5 |
| HNSW ef=200 | 4.36 | 229.4 | 1.0000 | 1479.5 |
| HNSW ef=500 | 10.72 | 93.3 | 1.0000 | 1479.5 |

Lectura: en datos sin estructura el HNSW necesita haces muy anchos y pierde
su ventaja (con `ef=1000` es 4× más lento que la fuerza bruta para un
recall de 0,65). En datos con estructura —el caso de los embeddings reales—
con `ef=50` iguala al exacto (recall 1,0) siendo ~8× más rápido (1,27 ms
frente a 9,97 ms), y con `ef=10` da 0,94 siendo ~18× más rápido.
(Tablas también en `benchmark_random.json` / `benchmark_clustered.json`;
índices persistidos en `idx_random/` e `idx_clustered/`.)
<!--/RESULTS-->

## Uso

```python
import numpy as np
from vectordb import VectorDB

db = VectorDB(dim=384, backend="hnsw", M=16, ef_construction=200, ef_search=50)
db.add(vectores, [{"cat": "libros", "price": 25}, ...])

ids, dists, metas = db.search(q, k=10, filter={"cat": "libros"})
db.save("./mi_indice")
db2 = VectorDB.load("./mi_indice")   # y se puede seguir añadiendo
db2.add(nuevos_vectores, [...])
```
