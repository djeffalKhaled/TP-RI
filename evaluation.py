# Evaluates all RI models on MED.QRY / MED.REL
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
from metrics import (precision, recall, f1_score, precision_at_k, r_precision, reciprocal_rank,
                     average_precision, mean_average_precision, interpolated_precision_recall,
                     interpolated_map, dcg_at_k, ndcg_at_k)

# setup variables --------------------------------------------
RESULTS_DIR = "results"
INDEX_DIR = "data"
K_PRF = 20          # cutoff for Precision / Recall / F1-Score
K_PREC = (5, 10)    # P@K
K_DCG = 20          # DCG@K and nDCG@K
PLOT_QUERY = 1
GAIN_N_QUERIES = 10
GAIN_BASELINE = "VSM (Cosine)"
RECALL_POINTS = np.linspace(0, 1, 11)


# ------------------------------------------------------------------
# Metrics for ONE ranked list
# ------------------------------------------------------------------
def evaluate_ranking(ranked, relevant):
    """
    ranked   : list of doc ids, best first (full ranking of the collection)
    relevant : set of relevant doc ids for the query
    Returns (dict of scalar metrics, (recall array, precision array, interpolated precision at 11 points))
    """
    top = ranked[:K_PRF]
    grades = {d: 1 for d in relevant}                 # binary relevance for DCG / nDCG
    _, interp11 = interpolated_precision_recall(ranked, relevant)

    m = {
        "Precision": precision(top, relevant),
        "Recall": recall(top, relevant),
        "F1-Score": f1_score(top, relevant),
    }
    for k in K_PREC:
        m[f"P@{k}"] = precision_at_k(ranked, relevant, k)
    m["R-Precision"] = r_precision(ranked, relevant)
    m["RR"] = reciprocal_rank(ranked, relevant)
    m["AP"] = average_precision(ranked, relevant)
    m["Interpolated AP"] = float(np.mean(interp11))
    m[f"DCG@{K_DCG}"] = dcg_at_k(ranked, grades, K_DCG)
    m[f"nDCG@{K_DCG}"] = ndcg_at_k(ranked, grades, K_DCG)

    # Raw precision-recall points (one per rank), used for the Precision-Recall curve
    found = np.cumsum([d in relevant for d in ranked])
    prec = found / np.arange(1, len(ranked) + 1)
    rec = found / len(relevant) if relevant else np.zeros(len(ranked))
    return m, (rec, prec, np.array(interp11))


# ------------------------------------------------------------------
# Running the models and aggregating the results
# ------------------------------------------------------------------
def evaluate_models(idx, models, queries, qrels, qids):
    """models: [(name, model)]. Returns per-query metrics, curves, scores and rankings."""
    collection = set(idx.doc_ids)
    rel_sets = {q: qrels[q] & collection for q in qids}
    rows, curves, scores, rankings = [], {}, {}, {}
    for qid in qids:
        terms = preprocess(queries[qid])
        for name, m in models:
            sc = m.score(terms, qid=qid)
            ranked = [d for d, _ in rank_docs(idx, sc)]
            metrics, curves[(name, qid)] = evaluate_ranking(ranked, rel_sets[qid])
            rows.append({"Model": name, "Query": qid, "#Relevant": len(rel_sets[qid]), **metrics})
            scores[(name, qid)], rankings[(name, qid)] = sc, ranked
    return dict(per_query=pd.DataFrame(rows), curves=curves, scores=scores,
                rankings=rankings, rel_sets=rel_sets)


def summarize(res, names, qids):
    """Mean of every metric over the queries. MAP and the mean 11-point curve use metrics.py."""
    per_query = res["per_query"]
    metric_cols = [c for c in per_query.columns if c not in ("Model", "Query", "#Relevant")]
    summary = (per_query.groupby("Model", sort=False)[metric_cols].mean()
               .rename(columns={"AP": "MAP", "Interpolated AP": "Interpolated MAP"}))
    mean_interp = {}
    for name in names:
        results = {q: res["rankings"][(name, q)] for q in qids}
        summary.loc[name, "MAP"] = mean_average_precision(results, res["rel_sets"])
        mean_interp[name] = np.array(interpolated_map(results, res["rel_sets"]))
        summary.loc[name, "Interpolated MAP"] = mean_interp[name].mean()
    return summary, mean_interp


def gain_table(per_query, qids):
    """Gain (%) on nDCG@K_DCG over the first GAIN_N_QUERIES queries, versus GAIN_BASELINE."""
    ncol = f"nDCG@{K_DCG}"
    first = qids[:GAIN_N_QUERIES]
    ndcg_first = per_query[per_query["Query"].isin(first)].groupby("Model", sort=False)[ncol].mean()
    base = ndcg_first[GAIN_BASELINE]
    return pd.DataFrame({
        f"mean {ncol} (first {len(first)} queries)": ndcg_first,
        f"Gain (%) vs {GAIN_BASELINE}": (ndcg_first - base) / base * 100 if base > 0 else np.nan,
    })


def mean_raw_curves(curves, names, qids):
    """Average (recall, precision) at each rank over all queries."""
    return {n: (np.mean([curves[(n, q)][0] for q in qids], axis=0),
                np.mean([curves[(n, q)][1] for q in qids], axis=0)) for n in names}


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
    "LTR (Ranking SVM)": "LTR",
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
        ("Precision", f"Precision at K={K_PRF}", "bar_precision"),
        ("Recall", f"Recall at K={K_PRF}", "bar_recall"),
        ("F1-Score", f"F1-Score at K={K_PRF}", "bar_f1"),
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
    queries, qrels = read_queries(), read_qrels()
    collection = set(idx.doc_ids)

    # Queries that have at least one relevant document
    qids = [q for q in sorted(queries) if qrels.get(q) and (qrels[q] & collection)]
    print(f"{len(qids)} queries evaluated, {idx.N} documents, {idx.V} terms")

    # The 12 models of the lab, with their display names defined here
    t0 = time.time()
    vsm, lsi = VSM(idx), LSI(idx, k=100)
    bir, bir_rel = BIR(idx, qrels, use_relevance=False), BIR(idx, qrels, use_relevance=True)
    ebir, ebir_rel = ExtendedBIR(idx, qrels, use_relevance=False), ExtendedBIR(idx, qrels, use_relevance=True)
    bm25 = BM25(idx, k1=1.2, b=0.75)
    lms = all_language_models(idx)
    ltr = LTR(idx, [vsm, lsi, bir, ebir, bm25] + lms, queries, qrels)   # combines the other models' scores
    models = [
        ("VSM (Cosine)", vsm), ("LSI (k=100)", lsi),
        ("BIR without relevance", bir), ("BIR with relevance", bir_rel),
        ("Extended BIR without relevance", ebir), ("Extended BIR with relevance", ebir_rel),
        ("BM25 (k1=1.2, b=0.75)", bm25),
        ("LM - MLE", lms[0]), ("LM - Add-1 (Laplace)", lms[1]),
        ("LM - Jelinek-Mercer (lambda=0.2)", lms[2]), ("LM - Dirichlet", lms[3]),
        ("LTR (Ranking SVM)", ltr),
    ]
    names = [n for n, _ in models]
    print(f"{len(models)} models ready ({time.time() - t0:.1f}s)")

    # ---------------- Evaluation + tables ----------------
    res = evaluate_models(idx, models, queries, qrels, qids)
    per_query = res["per_query"]
    per_query.to_csv(f"{RESULTS_DIR}/metrics_per_query.csv", index=False)

    summary, mean_interp = summarize(res, names, qids)
    summary.to_csv(f"{RESULTS_DIR}/metrics_summary.csv")

    gain = gain_table(per_query, qids)
    gain.to_csv(f"{RESULTS_DIR}/gain_ndcg20_first10.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("\n=== Mean metrics over all queries ===")
    print(summary.round(4).to_string())
    print("\n=== Gain (%) on nDCG@20, first 10 queries ===")
    print(gain.round(4).to_string())

    # ---------------- Plots ----------------
    curves = res["curves"]
    if PLOT_QUERY in qids:
        plot_pr({n: curves[(n, PLOT_QUERY)][:2] for n in names},
                f"Precision-Recall curve - Query {PLOT_QUERY}",
                f"{RESULTS_DIR}/pr_curve_q{PLOT_QUERY}.png")
        plot_interp({n: curves[(n, PLOT_QUERY)][2] for n in names},
                    f"Interpolated Precision-Recall curve - Query {PLOT_QUERY}",
                    f"{RESULTS_DIR}/interp_pr_curve_q{PLOT_QUERY}.png")

    plot_pr(mean_raw_curves(curves, names, qids),
            f"Mean Precision-Recall curve ({len(qids)} queries)",
            f"{RESULTS_DIR}/pr_curve_mean.png")
    plot_interp(mean_interp, f"Mean interpolated Precision-Recall curve ({len(qids)} queries)",
                f"{RESULTS_DIR}/interp_pr_curve_mean.png")

    make_bar_charts(summary, gain)
    print(f"\nAll results saved in '{RESULTS_DIR}/'")


if __name__ == "__main__":
    main()