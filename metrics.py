"""
evaluation.py - Lab 5, Task 1: evaluate all retrieval models on MED.QRY / MED.REL

Run:  python evaluation.py
Needs: the index files produced by indexing.py (in data/), plus documents/MED.QRY and documents/MED.REL.
Outputs (folder results/):
    metrics_per_query.csv      every metric, for every (model, query)
    metrics_summary.csv        mean over queries per model (MAP, interpolated MAP, ...)
    gain_ndcg20_first10.csv    Gain (%) on nDCG@20, first 10 queries
    pr_curve_q<ID>.png         Precision-Recall curve of the chosen query, all models
    interp_pr_curve_q<ID>.png  Interpolated PR curve (11 points) of the chosen query
    pr_curve_mean.png          Mean Precision-Recall curve over all queries
    interp_pr_curve_mean.png   Mean interpolated PR curve over all queries
    ltr_feature_weights.csv    Weights learned by the Ranking SVM (LTR)
    bar_*.png                  One bar chart per metric (precision, recall, F1, P@K, MAP, nDCG, ..., Gain)
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.indexation import Index, read_queries, read_qrels, preprocess, rank_docs
from models.vsm import VSM
from models.lsi import LSI
from models.bir import BIR, ExtendedBIR, BM25
from models.language_model import all_language_models
from models.ltr import LTR

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
RESULTS_DIR = "results"
INDEX_DIR = "data"         # folder holding the index files built by indexing.py
K_PRF = 20                 # cutoff used for Precision, Recall and F1 (single numbers)
K_PREC = (5, 10)           # P@K
K_DCG = 20                 # DCG@20 / nDCG@20
PLOT_QUERY = 1             # query used for the per-query PR plots
GAIN_N_QUERIES = 10        # Gain (%) computed on the first 10 queries
GAIN_BASELINE = "VSM (Cosine)"   # model the gain is measured against
RECALL_POINTS = np.linspace(0, 1, 11)   # 0.0, 0.1, ..., 1.0


# ------------------------------------------------------------------
# Metrics for ONE ranked list
# ------------------------------------------------------------------
def evaluate_ranking(ranked_ids, relevant):
    """
    ranked_ids : list of doc ids, best first (full ranking of the collection)
    relevant   : set of relevant doc ids for the query
    Returns (dict of scalar metrics, (recall array, precision array, interp. precision at 11 pts))
    """
    n = len(ranked_ids)
    R = len(relevant)
    rel = np.array([1.0 if d in relevant else 0.0 for d in ranked_ids])
    cum = np.cumsum(rel)
    ranks = np.arange(1, n + 1)
    prec = cum / ranks                       # precision after each rank
    rec = cum / R if R else np.zeros(n)      # recall after each rank

    def at(k, arr):
        return float(arr[min(k, n) - 1])

    m = {}
    # Precision / Recall / F1 at cutoff K_PRF
    p, r = at(K_PRF, prec), at(K_PRF, rec)
    m[f"Precision@{K_PRF}"] = p
    m[f"Recall@{K_PRF}"] = r
    m[f"F1@{K_PRF}"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    # P@K
    for k in K_PREC:
        m[f"P@{k}"] = at(k, prec)
    # R-Precision
    m["R-Precision"] = at(R, prec) if R else 0.0
    # Reciprocal Rank
    first = np.where(rel > 0)[0]
    m["RR"] = 1.0 / (first[0] + 1) if len(first) else 0.0
    # Average Precision
    m["AP"] = float((prec * rel).sum() / R) if R else 0.0
    # Interpolated precision (monotone envelope) and its 11-point values
    p_interp = np.maximum.accumulate(prec[::-1])[::-1]
    interp11 = np.zeros(len(RECALL_POINTS))
    for i, level in enumerate(RECALL_POINTS):
        idx = np.where(rec >= level - 1e-12)[0]
        interp11[i] = p_interp[idx[0]] if len(idx) else 0.0
    m["Interpolated AP"] = float(interp11.mean())
    # DCG@K and nDCG@K (binary gains)
    kk = min(K_DCG, n)
    discounts = 1.0 / np.log2(np.arange(2, kk + 2))
    dcg = float((rel[:kk] * discounts).sum())
    ideal = float(discounts[:min(R, kk)].sum())
    m[f"DCG@{K_DCG}"] = dcg
    m[f"nDCG@{K_DCG}"] = dcg / ideal if ideal > 0 else 0.0
    return m, (rec, prec, interp11)


# ------------------------------------------------------------------
# Plot helpers
# ------------------------------------------------------------------
def _style(i):
    colors = plt.get_cmap("tab20").colors
    lines = ["-", "--", "-.", ":"]
    return colors[i % len(colors)], lines[(i // 10) % len(lines)]


def plot_pr(curves, title, path):
    """curves: {model: (recall, precision)}"""
    plt.figure(figsize=(9, 6))
    for i, (name, (r, p)) in enumerate(curves.items()):
        c, ls = _style(i)
        plt.plot(r, p, label=name, color=c, linestyle=ls, linewidth=1.6)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_interp(curves, title, path):
    """curves: {model: interpolated precision at the 11 recall points}"""
    plt.figure(figsize=(9, 6))
    for i, (name, vals) in enumerate(curves.items()):
        c, ls = _style(i)
        plt.plot(RECALL_POINTS, vals, label=name, color=c, linestyle=ls,
                 marker="o", markersize=3, linewidth=1.6)
    plt.xlabel("Recall")
    plt.ylabel("Interpolated precision")
    plt.title(title)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ------------------------------------------------------------------
# Bar charts (one horizontal chart per metric, best model on top)
# ------------------------------------------------------------------
BAR_COLOR = "#247de0"
NEG_COLOR = "#d9534f"

SHORT_NAMES = {
    "VSM (Cosine)": "VSM",
    "LSI (k=100)": "LSI",
    "BIR without relevance": "BIR",
    "BIR with relevance": "BIR + rel.",
    "Extended BIR without relevance": "Ext. BIR",
    "Extended BIR with relevance": "Ext. BIR + rel.",
    "BM25 (k1=1.2, b=0.75)": "BM25",
    "LM - MLE": "LM MLE",
    "LM - Add-1 (Laplace)": "LM Add-1",
    "LM - Jelinek-Mercer (lambda=0.2)": "LM Jelinek-Mercer",
    "LM - Dirichlet": "LM Dirichlet",
    "LTR (Ranking SVM)": "LTR (Ranking SVM)",
}


def bar_chart(values, title, path, fmt="{:.3f}", signed=False):
    """Horizontal bars sorted from best (top) to worst, value written at the end of each bar."""
    values = values.sort_values(ascending=False)
    labels = [SHORT_NAMES.get(n, n) for n in values.index]
    vals = values.values.astype(float)
    colors = [NEG_COLOR if (signed and v < 0) else BAR_COLOR for v in vals]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(vals))
    ax.barh(y, vals, height=0.62, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11, color="#555555")
    ax.invert_yaxis()

    span = max(abs(vals).max(), 1e-9)
    pad = span * 0.012
    for yi, v in zip(y, vals):
        ax.text(v + (pad if v >= 0 else -pad), yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=11, color="#222222")

    lo = min(vals.min(), 0) if signed else 0
    hi = max(vals.max(), 0)
    ax.set_xlim(lo - (span * 0.12 if lo < 0 else 0), hi + span * 0.14)
    ax.xaxis.grid(True, color="#e3e3e3", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors="#666666", labelsize=10)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    if signed:
        ax.axvline(0, color="#888888", linewidth=0.9, zorder=4)
    ax.set_title(title, loc="left", fontsize=16, color="#222222", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_bar_charts(summary, gain):
    charts = [
        (f"Precision@{K_PRF}", f"Precision at K={K_PRF}", "bar_precision"),
        (f"Recall@{K_PRF}", f"Recall at K={K_PRF}", "bar_recall"),
        (f"F1@{K_PRF}", f"F1-Score at K={K_PRF}", "bar_f1"),
        ("P@5", "Precision@5", "bar_p_at_5"),
        ("P@10", "Precision@10", "bar_p_at_10"),
        ("R-Precision", "R-Precision", "bar_r_precision"),
        ("RR", "Mean Reciprocal Rank (MRR)", "bar_mrr"),
        ("MAP", "Mean Average Precision (MAP)", "bar_map"),
        ("Interpolated MAP", "Interpolated MAP (11 points)", "bar_map_interpolated"),
        (f"DCG@{K_DCG}", f"DCG@{K_DCG}", "bar_dcg"),
        (f"nDCG@{K_DCG}", f"nDCG@{K_DCG}", "bar_ndcg"),
    ]
    for col, title, fname in charts:
        bar_chart(summary[col], title, f"{RESULTS_DIR}/{fname}.png")

    bar_chart(gain.iloc[:, 1],
              f"Gain (%) on nDCG@{K_DCG}, first {GAIN_N_QUERIES} queries (vs {GAIN_BASELINE})",
              f"{RESULTS_DIR}/bar_gain.png", fmt="{:+.1f}%", signed=True)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    idx = Index(
        inverted_path=f"{INDEX_DIR}/InvertedIndex_Porter.txt",
        tf_path=f"{INDEX_DIR}/TF_matrix.npy",
        tfidf_path=f"{INDEX_DIR}/TFIDF_matrix.npy",
    )
    queries = read_queries()
    qrels = read_qrels()
    collection = set(idx.doc_ids)

    # Queries that have at least one relevant document
    qids = [q for q in sorted(queries) if qrels.get(q) and (qrels[q] & collection)]
    print(f"{len(qids)} queries evaluated, {idx.N} documents, {idx.V} terms")

    # The models of the lab + LTR, with their display names defined here
    # (evaluation.py does not depend on a .name attribute inside the model classes)
    t0 = time.time()
    vsm, lsi = VSM(idx), LSI(idx, k=100)
    bir, bir_rel = BIR(idx, qrels, use_relevance=False), BIR(idx, qrels, use_relevance=True)
    ebir, ebir_rel = ExtendedBIR(idx, qrels, use_relevance=False), ExtendedBIR(idx, qrels, use_relevance=True)
    bm25 = BM25(idx, k1=1.2, b=0.75)
    lms = all_language_models(idx)          # MLE, Add-1, Jelinek-Mercer, Dirichlet (this order)

    # Learning to Rank (pairwise Ranking SVM); features = the 9 models that use no judgments
    print("Training LTR (Ranking SVM, cross-validation by query)...")
    ltr = LTR(idx, [vsm, lsi, bir, ebir, bm25] + lms, queries, qrels)

    models = [
        ("VSM (Cosine)", vsm),
        ("LSI (k=100)", lsi),
        ("BIR without relevance", bir),
        ("BIR with relevance", bir_rel),
        ("Extended BIR without relevance", ebir),
        ("Extended BIR with relevance", ebir_rel),
        ("BM25 (k1=1.2, b=0.75)", bm25),
        ("LM - MLE", lms[0]),
        ("LM - Add-1 (Laplace)", lms[1]),
        ("LM - Jelinek-Mercer (lambda=0.2)", lms[2]),
        ("LM - Dirichlet", lms[3]),
        ("LTR (Ranking SVM)", ltr),
    ]
    print(f"{len(models)} models ready ({time.time() - t0:.1f}s)")

    rows = []
    interp_store = {name: [] for name, _ in models}     # per query 11-pt interpolated precision
    rawcurve_store = {name: [] for name, _ in models}   # per query (recall, precision) over all ranks
    plot_raw, plot_interp_q = {}, {}

    for qid in qids:
        terms = preprocess(queries[qid])
        relevant = qrels[qid] & collection
        for name, m in models:
            scores = m.score(terms, qid=qid)
            ranked = [d for d, _ in rank_docs(idx, scores)]
            metrics, (rec, prec, interp11) = evaluate_ranking(ranked, relevant)
            rows.append({"Model": name, "Query": qid, "#Relevant": len(relevant), **metrics})
            interp_store[name].append(interp11)
            rawcurve_store[name].append((rec, prec))
            if qid == PLOT_QUERY:
                plot_raw[name] = (rec, prec)
                plot_interp_q[name] = interp11

    # ---------------- Tables ----------------
    per_query = pd.DataFrame(rows)
    per_query.to_csv(f"{RESULTS_DIR}/metrics_per_query.csv", index=False)

    metric_cols = [c for c in per_query.columns if c not in ("Model", "Query", "#Relevant")]
    summary = per_query.groupby("Model", sort=False)[metric_cols].mean()
    summary = summary.rename(columns={"AP": "MAP", "Interpolated AP": "Interpolated MAP"})
    summary.to_csv(f"{RESULTS_DIR}/metrics_summary.csv")

    # Gain (%) on nDCG@20 - first 10 queries, versus GAIN_BASELINE
    ncol = f"nDCG@{K_DCG}"
    first = qids[:GAIN_N_QUERIES]
    sub = per_query[per_query["Query"].isin(first)]
    ndcg_first = sub.groupby("Model", sort=False)[ncol].mean()
    base = ndcg_first[GAIN_BASELINE]
    gain = pd.DataFrame({
        f"mean {ncol} (first {len(first)} queries)": ndcg_first,
        f"Gain (%) vs {GAIN_BASELINE}": (ndcg_first - base) / base * 100 if base > 0 else np.nan,
    })
    gain.to_csv(f"{RESULTS_DIR}/gain_ndcg20_first10.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("\n=== Mean metrics over all queries ===")
    print(summary.round(4).to_string())
    print("\n=== Gain (%) on nDCG@20, first 10 queries ===")
    print(gain.round(4).to_string())

    # ---------------- Plots ----------------
    if plot_raw:
        plot_pr(plot_raw, f"Precision-Recall curve - Query {PLOT_QUERY}",
                f"{RESULTS_DIR}/pr_curve_q{PLOT_QUERY}.png")
        plot_interp(plot_interp_q, f"Interpolated Precision-Recall curve - Query {PLOT_QUERY}",
                    f"{RESULTS_DIR}/interp_pr_curve_q{PLOT_QUERY}.png")

    # Mean PR curve: average (recall, precision) at each rank over all queries
    mean_raw = {}
    for name, lst in rawcurve_store.items():
        mean_raw[name] = (np.mean([r for r, _ in lst], axis=0),
                          np.mean([p for _, p in lst], axis=0))
    plot_pr(mean_raw, f"Mean Precision-Recall curve ({len(qids)} queries)",
            f"{RESULTS_DIR}/pr_curve_mean.png")

    # Mean interpolated PR curve
    mean_interp = {name: np.mean(v, axis=0) for name, v in interp_store.items()}
    plot_interp(mean_interp, f"Mean interpolated Precision-Recall curve ({len(qids)} queries)",
                f"{RESULTS_DIR}/interp_pr_curve_mean.png")

    # Bar charts comparing the models
    make_bar_charts(summary, gain)

    # LTR: learned feature weights (table + chart)
    weights = pd.Series(ltr.feature_weights(), name="SVM weight")
    weights.to_csv(f"{RESULTS_DIR}/ltr_feature_weights.csv", header=True)
    bar_chart(weights, "LTR (Ranking SVM) - learned feature weights",
              f"{RESULTS_DIR}/bar_ltr_weights.png", fmt="{:+.2f}", signed=True)
    print("\n=== LTR feature weights ===")
    print(weights.round(4).to_string())

    print(f"\nAll results saved in '{RESULTS_DIR}/'")


if __name__ == "__main__":
    main()