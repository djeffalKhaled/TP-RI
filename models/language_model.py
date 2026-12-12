"""
language_model.py - Query Likelihood language models
    score(d, q) = sum_{t in q} count(t,q) * log P(t | d)       (log-domain)

Models:
  - MLE                 P(t|d) = tf / |d|
  - Add-1 (Laplace)     P(t|d) = (tf + 1) / (|d| + |V|)
  - Jelinek-Mercer      P(t|d) = (1 - lam) * tf/|d| + lam * P(t|C)       (lam = 0.2)
  - Dirichlet           P(t|d) = (tf + mu * P(t|C)) / (|d| + mu)
where P(t|C) = cf(t) / |C|.

MLE gives P = 0 for unseen terms (log 0 = -inf). To keep scores comparable,
probabilities are floored at EPS, so documents matching more query terms still rank higher.
"""
import numpy as np
from models.indexation import Index, read_queries, preprocess, rank_docs

EPS = 1e-12


class LanguageModel:
    def __init__(self, index, smoothing="mle", lam=0.2, mu=None):
        self.idx = index
        self.smoothing = smoothing
        self.lam = lam
        # Dirichlet mu: default = average document length (adjust if your lab formula differs)
        self.mu = mu if mu is not None else index.avg_len
        names = {
            "mle": "LM - MLE",
            "laplace": "LM - Add-1 (Laplace)",
            "jm": f"LM - Jelinek-Mercer (lambda={lam})",
            "dirichlet": f"LM - Dirichlet (mu={self.mu:.1f})",
        }
        self.name = names[smoothing]
        self.p_coll = index.cf / index.total_terms           # P(t|C)

    def _prob(self, cols):
        idx = self.idx
        tf = idx.TF[:, cols]                                  # N x q
        dl = idx.doc_len[:, None]                             # N x 1
        pc = self.p_coll[cols][None, :]                       # 1 x q
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.smoothing == "mle":
                p = np.where(dl > 0, tf / dl, 0.0)
            elif self.smoothing == "laplace":
                p = (tf + 1.0) / (dl + idx.V)
            elif self.smoothing == "jm":
                pml = np.where(dl > 0, tf / dl, 0.0)
                p = (1 - self.lam) * pml + self.lam * pc
            elif self.smoothing == "dirichlet":
                p = (tf + self.mu * pc) / (dl + self.mu)
            else:
                raise ValueError(self.smoothing)
        return np.maximum(p, EPS)

    def score(self, terms, qid=None):
        counts = self.idx.query_counts(terms)                 # {col: count}
        if not counts:
            return np.zeros(self.idx.N)
        cols = list(counts.keys())
        w = np.array([counts[c] for c in cols], dtype=np.float64)
        return np.log(self._prob(cols)) @ w


def all_language_models(index):
    return [
        LanguageModel(index, "mle"),
        LanguageModel(index, "laplace"),
        LanguageModel(index, "jm", lam=0.2),
        LanguageModel(index, "dirichlet"),
    ]