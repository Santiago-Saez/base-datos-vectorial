"""Base de datos vectorial desde cero: brute-force + HNSW + persistencia + filtros."""
from .distance import euclidean_distance, cosine_distance
from .brute import BruteForceIndex
from .hnsw import HNSWIndex
from .store import VectorDB

__all__ = ["euclidean_distance", "cosine_distance", "BruteForceIndex", "HNSWIndex", "VectorDB"]
