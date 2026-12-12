"""
bir.py - Probabilistic models
  - Classic BIR (Binary Independence Retrieval), without / with relevance data
  - Extended BIR, without / with relevance data
  - BM25 (k1=1.2, b=0.75)

Notation: N = #docs, n_t = #docs containing t, S = #relevant docs for the query,
s_t = #relevant docs containing t.
"""
import numpy as np
from models.indexation import Index, read_queries, read_qrels, preprocess, rank_docs


class BIR:
    """
    Classic BIR: RSV(d,q) = sum_{t in q ∩ d} c_t      (binary document representation)

    Without relevance data (p_t = 0.5):
        c_t = log( (N - n_t + 0.5) / (n_t + 0.5) )
    With relevance data (Robertson / Sparck Jones, +0.5 smoothing):
        c_t = log( [(s_t+0.5)/(S-s_t+0.5)] / [(n_t-s_t+0.5)/(N-n_t-S+s_t+0.5)] )
    """

    def __init__(self, index, qrels=None, use_relevance=False):
        self.idx = index
        self.qrels = qrels or {}
        self.use_relevance = use_relevance
        self.name = "BIR " + ("with relevance" if use_relevance else "without relevance")
        self.B = (index.TF > 0).astype(np.float64)       # binary doc-term matrix

    def term_weights(self, cols, qid=None):
        idx, N = self.idx, self.idx.N
        n = idx.nt[cols].astype(np.float64)
        if not self.use_relevance:
            return np.log((N - n + 0.5) / (n + 0.5))
        rel_rows = [idx.d_index[d] for d in self.qrels.get(qid, set()) if d in idx.d_index]
        S = len(rel_rows)
        s = self.B[rel_rows][:, cols].sum(axis=0) if S else np.zeros(len(cols))
        num = (s + 0.5) / (S - s + 0.5)
        den = (n - s + 0.5) / (N - n - S + s + 0.5)
        return np.log(num / den)

    def doc_matrix(self):
        return self.B

    def score(self, terms, qid=None):
        cols = sorted(set(self.idx.query_cols(terms)))   # query terms are binary
        if not cols:
            return np.zeros(self.idx.N)
        c = self.term_weights(cols, qid)
        return self.doc_matrix()[:, cols] @ c


class ExtendedBIR(BIR):
    """
    Extended BIR: same c_t as the classic BIR, but the binary document
    representation is replaced by a normalised term frequency
        w_td = tf(t,d) / max_tf(d)
    RSV(d,q) = sum_{t in q} w_td * c_t
    """

    def __init__(self, index, qrels=None, use_relevance=False):
        super().__init__(index, qrels, use_relevance)
        self.name = "Extended BIR " + ("with relevance" if use_relevance else "without relevance")
        mx = index.TF.max(axis=1, keepdims=True)
        mx[mx == 0] = 1.0
        self.W = index.TF / mx

    def doc_matrix(self):
        return self.W


class BM25:
    """
    BM25 with k1 = 1.2, b = 0.75, binary query weights
        idf(t) = log(1 + (N - n_t + 0.5) / (n_t + 0.5))
        RSV    = sum_t idf(t) * tf (k1+1) / ( tf + k1 (1 - b + b |d|/avgdl) )
    """

    def __init__(self, index, k1=1.2, b=0.75):
        self.idx, self.k1, self.b = index, k1, b
        self.name = f"BM25 (k1={k1}, b={b})"
        n = index.nt.astype(np.float64)
        self.idf = np.log(1 + (index.N - n + 0.5) / (n + 0.5))

    def score(self, terms, qid=None):
        idx = self.idx
        cols = sorted(set(idx.query_cols(terms)))
        if not cols:
            return np.zeros(idx.N)
        tf = idx.TF[:, cols]
        norm = self.k1 * (1 - self.b + self.b * idx.doc_len / idx.avg_len)
        part = tf * (self.k1 + 1) / (tf + norm[:, None])
        return part @ self.idf[cols]