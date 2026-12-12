"""
streamlitUI.py - Lab 5, Task 2: simple web UI to explore the retrieval models on MEDLINE

Run (from the project root, next to evaluation.py):
    pip install streamlit
    streamlit run streamlitUI.py

The UI lets you:
    - select a query of MED.QRY
    - see the ranked results of any model for that query
    - see the evaluation metrics (for the selected query and averaged over all queries)
    - see the Precision-Recall curves and the interpolated Precision-Recall curves
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from models.indexation import Index, read_queries, read_qrels, preprocess, rank_docs, MED_ALL
from models.vsm import VSM
from models.lsi import LSI
from models.bir import BIR, ExtendedBIR, BM25
from models.language_model import all_language_models
from models.ltr import LTR
from evaluation import (evaluate_ranking, RECALL_POINTS, INDEX_DIR, K_DCG, K_PRF,
                        GAIN_N_QUERIES, GAIN_BASELINE, SHORT_NAMES, BAR_COLOR, NEG_COLOR)

st.set_page_config(page_title="MEDLINE - IR Systems Evaluation", layout="wide")


# ------------------------------------------------------------------
# Data loading + running all models (computed once, then cached)
# ------------------------------------------------------------------
def read_docs(path):
    """MED.ALL -> {doc_id: abstract text}"""
    docs, doc_id, buf, in_text = {}, None, [], False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                if doc_id is not None:
                    docs[doc_id] = " ".join(buf).strip()
                doc_id = int(line.split()[1])
                buf, in_text = [], False
            elif line.startswith(".W"):
                in_text = True
            elif in_text:
                buf.append(line.strip())
    if doc_id is not None:
        docs[doc_id] = " ".join(buf).strip()
    return docs


@st.cache_resource(show_spinner="Loading the index and training the models (first launch only)...")
def load_all():
    idx = Index(
        inverted_path=f"{INDEX_DIR}/InvertedIndex_Porter.txt",
        tf_path=f"{INDEX_DIR}/TF_matrix.npy",
        tfidf_path=f"{INDEX_DIR}/TFIDF_matrix.npy",
    )
    queries, qrels, docs = read_queries(), read_qrels(), read_docs(MED_ALL)
    collection = set(idx.doc_ids)
    qids = [q for q in sorted(queries) if qrels.get(q) and (qrels[q] & collection)]

    # Same models, same names and same parameters as evaluation.py
    vsm, lsi = VSM(idx), LSI(idx, k=100)
    bir, bir_rel = BIR(idx, qrels, use_relevance=False), BIR(idx, qrels, use_relevance=True)
    ebir, ebir_rel = ExtendedBIR(idx, qrels, use_relevance=False), ExtendedBIR(idx, qrels, use_relevance=True)
    bm25 = BM25(idx, k1=1.2, b=0.75)
    lms = all_language_models(idx)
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

    rows, scores, curves = [], {}, {}
    for qid in qids:
        terms = preprocess(queries[qid])
        relevant = qrels[qid] & collection
        for name, m in models:
            sc = m.score(terms, qid=qid)
            ranked = [d for d, _ in rank_docs(idx, sc)]
            metrics, (rec, prec, interp11) = evaluate_ranking(ranked, relevant)
            rows.append({"Model": name, "Query": qid, "#Relevant": len(relevant), **metrics})
            scores[(name, qid)] = sc
            curves[(name, qid)] = (rec, prec, interp11)

    per_query = pd.DataFrame(rows)
    metric_cols = [c for c in per_query.columns if c not in ("Model", "Query", "#Relevant")]
    summary = per_query.groupby("Model", sort=False)[metric_cols].mean()
    summary = summary.rename(columns={"AP": "MAP", "Interpolated AP": "Interpolated MAP"})

    ncol = f"nDCG@{K_DCG}"
    first = qids[:GAIN_N_QUERIES]
    ndcg_first = per_query[per_query["Query"].isin(first)].groupby("Model", sort=False)[ncol].mean()
    base = ndcg_first[GAIN_BASELINE]
    gain = pd.DataFrame({
        f"Mean {ncol} (first {len(first)} queries)": ndcg_first,
        f"Gain (%) vs {GAIN_BASELINE}": (ndcg_first - base) / base * 100 if base > 0 else np.nan,
    })

    return dict(idx=idx, queries=queries, qrels=qrels, docs=docs, qids=qids,
                model_names=[n for n, _ in models], per_query=per_query,
                summary=summary, gain=gain, scores=scores, curves=curves)


# ------------------------------------------------------------------
# Plot helpers (return matplotlib figures)
# ------------------------------------------------------------------
def bar_fig(values, title, fmt="{:.3f}", signed=False):
    """Horizontal bars sorted best to worst, value at the end of each bar."""
    values = values.sort_values(ascending=False)
    labels = [SHORT_NAMES.get(n, n) for n in values.index]
    vals = values.values.astype(float)
    colors = [NEG_COLOR if (signed and v < 0) else BAR_COLOR for v in vals]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(vals))
    ax.barh(y, vals, height=0.62, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, color="#555555")
    ax.invert_yaxis()
    span = max(abs(vals).max(), 1e-9)
    pad = span * 0.012
    for yi, v in zip(y, vals):
        ax.text(v + (pad if v >= 0 else -pad), yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=10, color="#222222")
    lo = min(vals.min(), 0) if signed else 0
    hi = max(vals.max(), 0)
    ax.set_xlim(lo - (span * 0.12 if lo < 0 else 0), hi + span * 0.14)
    ax.xaxis.grid(True, color="#e3e3e3", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    if signed:
        ax.axvline(0, color="#888888", linewidth=0.9, zorder=4)
    ax.set_title(title, loc="left", fontsize=14, color="#222222", pad=12)
    fig.tight_layout()
    return fig


def curve_fig(series, title, ylabel, interpolated):
    """series: {model: (x, y)} ; x = recall (or the 11 recall points)."""
    cmap = plt.get_cmap("tab20").colors
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, (x, y)) in enumerate(series.items()):
        ax.plot(x, y, label=SHORT_NAMES.get(name, name), color=cmap[i % 20],
                linestyle=["-", "--", "-.", ":"][(i // 10) % 4], linewidth=1.8,
                marker="o" if interpolated else None, markersize=3)
    ax.set_xlabel("Recall")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.set_title(title, loc="left", fontsize=13)
    if series:
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
st.title("MEDLINE - Information Retrieval Systems Evaluation")

try:
    D = load_all()
except FileNotFoundError as e:
    st.error(f"File not found: {e.filename}. Run `python indexing.py` first and start the app "
             "from the project root (the folder containing `documents/` and `data/`).")
    st.stop()

idx, docs, qids = D["idx"], D["docs"], D["qids"]
model_names, per_query, summary, gain = D["model_names"], D["per_query"], D["summary"], D["gain"]

# ---- Sidebar: query selection ----
st.sidebar.header("Query")
qid = st.sidebar.selectbox(
    "Select a query (MED.QRY)", qids,
    format_func=lambda q: f"Q{q} - {D['queries'][q][:55]}...")
relevant = D["qrels"][qid] & set(idx.doc_ids)
terms = preprocess(D["queries"][qid])

st.sidebar.markdown("**Query text**")
st.sidebar.write(D["queries"][qid])
st.sidebar.markdown("**Processed terms** (stop words removed, Porter stemming)")
st.sidebar.code(" ".join(terms) if terms else "(empty)")
st.sidebar.metric("Relevant documents (MED.REL)", len(relevant))

tab_res, tab_q, tab_all, tab_pr = st.tabs(
    ["Ranked results", "Metrics - this query", "Metrics - all queries", "Precision-Recall curves"])


# ---- Tab 1: ranked results ----
with tab_res:
    c1, c2 = st.columns([2, 1])
    model = c1.selectbox("Model", model_names, key="res_model")
    top_k = c2.slider("Documents to display", 5, 50, 20, key="res_k")

    row = per_query[(per_query["Model"] == model) & (per_query["Query"] == qid)].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P@10", f"{row['P@10']:.3f}")
    m2.metric("Average precision", f"{row['AP']:.3f}")
    m3.metric(f"nDCG@{K_DCG}", f"{row[f'nDCG@{K_DCG}']:.3f}")
    m4.metric("R-Precision", f"{row['R-Precision']:.3f}")

    ranked = rank_docs(idx, D["scores"][(model, qid)], top_k=top_k)
    table = pd.DataFrame([{
        "Rank": i + 1, "Doc": d, "Score": round(s, 4),
        "Relevant": "yes" if d in relevant else "",
        "Abstract": docs.get(d, "")[:230] + ("..." if len(docs.get(d, "")) > 230 else ""),
    } for i, (d, s) in enumerate(ranked)])
    styled = table.style.apply(
        lambda r: ["background-color: #d9f2d9"] * len(r) if r["Relevant"] == "yes" else [""] * len(r),
        axis=1)
    st.caption("Rows highlighted in green are relevant according to MED.REL.")
    st.dataframe(styled, hide_index=True)

    with st.expander("Read a full document"):
        pick = st.selectbox("Document", [d for d, _ in ranked], key="res_doc")
        st.write(docs.get(pick, ""))


# ---- Tab 2: metrics for the selected query ----
with tab_q:
    st.subheader(f"All models on Q{qid}")
    q_table = per_query[per_query["Query"] == qid].set_index("Model").drop(columns=["Query", "#Relevant"])
    st.dataframe(q_table.style.format("{:.3f}").highlight_max(axis=0, color="#d9f2d9"))
    metric_q = st.selectbox("Metric to plot", list(q_table.columns), key="q_metric",
                            index=list(q_table.columns).index(f"nDCG@{K_DCG}"))
    show(bar_fig(q_table[metric_q], f"{metric_q} - Q{qid}"))


# ---- Tab 3: metrics averaged over all queries ----
with tab_all:
    st.subheader(f"Mean over the {len(qids)} queries")
    st.dataframe(summary.style.format("{:.3f}").highlight_max(axis=0, color="#d9f2d9"))
    metric_all = st.selectbox("Metric to plot", list(summary.columns), key="all_metric",
                              index=list(summary.columns).index("MAP"))
    show(bar_fig(summary[metric_all], metric_all))

    st.subheader(f"Gain (%) on nDCG@{K_DCG} - first {GAIN_N_QUERIES} queries")
    st.dataframe(gain.style.format("{:.3f}"))
    show(bar_fig(gain.iloc[:, 1], f"Gain (%) vs {GAIN_BASELINE}", fmt="{:+.1f}%", signed=True))


# ---- Tab 4: Precision-Recall curves ----
with tab_pr:
    default = [m for m in ("VSM (Cosine)", "BM25 (k1=1.2, b=0.75)", "LM - Dirichlet", "LTR (Ranking SVM)")
               if m in model_names]
    chosen = st.multiselect("Models to compare", model_names, default=default, key="pr_models")

    st.subheader(f"Query Q{qid}")
    left, right = st.columns(2)
    with left:
        show(curve_fig({m: D["curves"][(m, qid)][:2] for m in chosen},
                       "Precision-Recall curve", "Precision", interpolated=False))
    with right:
        show(curve_fig({m: (RECALL_POINTS, D["curves"][(m, qid)][2]) for m in chosen},
                       "Interpolated Precision-Recall (11 points)", "Interpolated precision",
                       interpolated=True))

    st.subheader(f"Mean over the {len(qids)} queries")
    left, right = st.columns(2)
    mean_raw, mean_interp = {}, {}
    for m in chosen:
        recs = np.mean([D["curves"][(m, q)][0] for q in qids], axis=0)
        precs = np.mean([D["curves"][(m, q)][1] for q in qids], axis=0)
        mean_raw[m] = (recs, precs)
        mean_interp[m] = (RECALL_POINTS, np.mean([D["curves"][(m, q)][2] for q in qids], axis=0))
    with left:
        show(curve_fig(mean_raw, "Mean Precision-Recall curve", "Precision", interpolated=False))
    with right:
        show(curve_fig(mean_interp, "Mean interpolated Precision-Recall", "Interpolated precision",
                       interpolated=True))