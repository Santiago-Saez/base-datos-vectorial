"""Distancias euclídea y coseno, vectorizadas con numpy."""
import numpy as np


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / denom)


def batch_euclidean(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x
    q2 = float(np.dot(query, query))
    m2 = np.einsum("ij,ij->i", matrix, matrix)
    cross = matrix @ query
    d2 = q2 + m2 - 2.0 * cross
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def batch_cosine_from_normalized(query_n: np.ndarray, matrix_n: np.ndarray) -> np.ndarray:
    # vectores ya normalizados: dist = 1 - dot
    return 1.0 - (matrix_n @ query_n)
