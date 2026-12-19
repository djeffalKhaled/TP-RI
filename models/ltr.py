# PAIRWISE RANKING SVM IMPLEMENTATION
import numpy as np
from sklearn.svm import LinearSVC

from models.indexation import preprocess

BASE_FEATURE_NAMES = [
    "VSM", "LSI", "BIR", "Ext. BIR", "BM25",
    "LM MLE", "LM Add-1", "LM Jelinek-Mercer", "LM Dirichlet",
]
EXTRA_FEATURE_NAMES = ["Query-term coverage", "Document length"]


def _minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


class LTR:
    def __init__(self, index, base_models, queries, qrels, n_folds=5, seed=42,
                 C=1.0, pairs_per_query=5000):
        assert len(base_models) == len(BASE_FEATURE_NAMES)
        self.idx = index
        self.base_models = base_models
        self.feature_names = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES
        self.C, self.pairs_per_query, self.seed = C, pairs_per_query, seed
        self.B = (index.TF > 0)
        ll = np.log1p(index.doc_len)
        self.len_feat = ll / ll.max() if ll.max() > 0 else ll

        collection = set(index.doc_ids)
        self.qids = [q for q in sorted(queries) if qrels.get(q) and (qrels[q] & collection)]
        self.X, self.y = {}, {}
        for q in self.qids:
            self.X[q] = self.features(preprocess(queries[q]))
            rel = qrels[q] & collection
            self.y[q] = np.array([1 if d in rel else 0 for d in index.doc_ids])

        self._cross_validate(n_folds)
        self._fit_final()

    # features ----------------
    def features(self, terms):
        cols = [_minmax(np.asarray(m.score(terms), dtype=float)) for m in self.base_models]
        qcols = sorted(set(self.idx.query_cols(terms)))
        coverage = self.B[:, qcols].sum(axis=1) / len(qcols) if qcols else np.zeros(self.idx.N)
        cols += [coverage, self.len_feat]
        return np.column_stack(cols)

    # pair construction + training ----------------
    def _make_pairs(self, train_qids, rng):
        diffs, labels = [], []
        for q in train_qids:
            pos = np.where(self.y[q] == 1)[0]
            neg = np.where(self.y[q] == 0)[0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            p = rng.choice(pos, self.pairs_per_query)
            n = rng.choice(neg, self.pairs_per_query)
            d = self.X[q][p] - self.X[q][n]
            flip = rng.rand(self.pairs_per_query) < 0.5
            d[flip] *= -1
            diffs.append(d)
            labels.append(np.where(flip, -1, 1))
        return np.vstack(diffs), np.concatenate(labels)

    def _fit(self, train_qids):
        rng = np.random.RandomState(self.seed)
        X, y = self._make_pairs(train_qids, rng)
        svm = LinearSVC(C=self.C, fit_intercept=False, dual=False, max_iter=10000)
        svm.fit(X, y)
        return svm.coef_.ravel()                       # weight vector w

    def _cross_validate(self, n_folds):
        rng = np.random.RandomState(self.seed)
        order = list(self.qids)
        rng.shuffle(order)
        n_folds = min(n_folds, len(order))
        folds = [order[i::n_folds] for i in range(n_folds)]
        self.oof = {}
        for k, test_qids in enumerate(folds, 1):
            train_qids = [q for q in order if q not in test_qids]
            w = self._fit(train_qids)
            for q in test_qids:
                self.oof[q] = self.X[q] @ w
            print(f"  LTR fold {k}/{n_folds} done ({len(train_qids)} train / {len(test_qids)} test queries)")

    def _fit_final(self):
        self.w = self._fit(self.qids)

    # ranking ----------------
    def score(self, terms, qid=None):
        if qid in self.oof:
            return self.oof[qid]
        return self.features(terms) @ self.w 

    def feature_weights(self):
        return dict(zip(self.feature_names, self.w))