# Vector Space Model (Cosine similarity)
import numpy as np
from models.indexation import Index, read_queries, preprocess, rank_docs

# Cosine similarity
def cosine(M, q):
    qn = np.linalg.norm(q)
    dn = np.linalg.norm(M, axis=1)
    denom = dn * qn
    out = np.zeros(M.shape[0])
    ok = denom > 0
    out[ok] = (M[ok] @ q) / denom[ok]
    return out


class VSM:
    def __init__(self, index):
        self.idx = index

    # takes query to score it
    def score(self, terms, qid=None):
        q = self.idx.query_binary(terms)
        return cosine(self.idx.TFIDF, q)


if __name__ == "__main__":
    idx = Index()
    q1 = preprocess(read_queries()[1])
    m = VSM(idx)
    print(m.name, rank_docs(idx, m.score(q1), top_k=5))