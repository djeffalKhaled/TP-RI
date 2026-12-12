# the fondamental indexing funcs for each model
import numpy as np
import nltk
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

nltk.download("stopwords", quiet=True)


DATA_DIR = "documents"
MED_ALL = f"{DATA_DIR}/MED.ALL"
MED_QRY = f"{DATA_DIR}/MED.QRY"
MED_REL = f"{DATA_DIR}/MED.REL"


_tokenizer = RegexpTokenizer(
    r'(?:[A-Za-z]\.)+'
    r'|[A-Za-z]+[\-@]\d+(?:\.\d+)?'
    r'|\d+(?:[\.\,\-]\d+)*%?'
    r'|[A-Za-z]+'
)
_STOP = set(stopwords.words("english"))
_porter = PorterStemmer()


def preprocess(text):
    terms = _tokenizer.tokenize(text)
    terms = [t for t in terms if t.lower() not in _STOP]
    return [_porter.stem(t) for t in terms]

def read_queries(path=MED_QRY):
    """Returns {query_id: raw_text}."""
    queries, qid, buf, in_text = {}, None, [], False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                if qid is not None:
                    queries[qid] = " ".join(buf).strip()
                qid = int(line.split()[1])
                buf, in_text = [], False
            elif line.startswith(".W"):
                in_text = True
            elif in_text:
                buf.append(line.strip())
    if qid is not None:
        queries[qid] = " ".join(buf).strip()
    return queries


def read_qrels(path=MED_REL):
    """MED.REL lines look like: <query_id> 0 <doc_id> 1  ->  {query_id: set(doc_ids)}"""
    qrels = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                qrels.setdefault(int(p[0]), set()).add(int(p[2]))
    return qrels


# ---- Index ----
class Index:
    """Everything the models need, loaded from the files produced by indexing.py."""

    def __init__(self, inverted_path="InvertedIndex_Porter.txt",
                 tf_path="TF_matrix.npy", tfidf_path="TFIDF_matrix.npy"):
        terms, docs = set(), set()
        with open(inverted_path, "r", encoding="utf-8") as f:
            for line in f:
                t, d, _, _ = line.split()
                terms.add(t)
                docs.add(int(d))
        self.vocab = sorted(terms)                 # same order as in indexing.py
        self.doc_ids = sorted(docs)
        self.t_index = {t: i for i, t in enumerate(self.vocab)}
        self.d_index = {d: i for i, d in enumerate(self.doc_ids)}

        self.TF = np.load(tf_path).astype(np.float64)        # raw counts   (N x V)
        self.TFIDF = np.load(tfidf_path).astype(np.float64)  # tf-idf       (N x V)
        assert self.TF.shape == (len(self.doc_ids), len(self.vocab)), \
            "Matrix shape does not match the inverted index - re-run indexing.py"

        self.N, self.V = self.TF.shape
        self.doc_len = self.TF.sum(axis=1)                   # |d|
        self.avg_len = self.doc_len.mean()
        self.nt = (self.TF > 0).sum(axis=0)                  # document frequency
        self.cf = self.TF.sum(axis=0)                        # collection frequency
        self.total_terms = self.cf.sum()                     # |C|

    # query helpers
    def query_cols(self, terms):
        """Column indices of the query terms that exist in the vocabulary (OOV dropped)."""
        return [self.t_index[t] for t in terms if t in self.t_index]

    def query_binary(self, terms):
        """Binary query vector (Lab 2: weight 1 if term in query, else 0)."""
        q = np.zeros(self.V)
        for c in self.query_cols(terms):
            q[c] = 1.0
        return q

    def query_counts(self, terms):
        """{column: count in query}, used by the language models."""
        return Counter(self.query_cols(terms))


def rank_docs(index, scores, top_k=None):
    """Returns [(doc_id, score), ...] sorted by descending score (stable on ties)."""
    order = np.argsort(-scores, kind="stable")
    if top_k:
        order = order[:top_k]
    return [(index.doc_ids[i], float(scores[i])) for i in order]