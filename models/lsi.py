"""
lsi.py - Latent Semantic Indexing (k=100)
Queries use a binary weighting scheme (Lab 2).
"""
import numpy as np
from models.indexation import Index, read_queries, preprocess, rank_docs
from models.vsm import cosine


class LSI:
    """
    Latent Semantic Indexing: truncated SVD of the TF-IDF matrix A (N x V)
        A ~ T_k S_k D_k^T
    Documents are represented as  d_k = A D_k  (= T_k S_k)
    Query is folded in as         q_k = q D_k
    Ranking by cosine in the k-dimensional latent space.
    """
    def __init__(self, index, k=100):
        self.idx = index
        self.k = min(k, min(index.TFIDF.shape))
        T, S, Dt = np.linalg.svd(index.TFIDF, full_matrices=False) # W = T S D^T
        self.Dk = Dt[:self.k].T # term-concept matrix D_k)
        self.doc_vecs = T[:, :self.k] * S[:self.k] # N x k  (T_k S_k)

    def score(self, terms, qid=None):
        q = self.idx.query_binary(terms)
        qk = q @ self.Dk
        return cosine(self.doc_vecs, qk)