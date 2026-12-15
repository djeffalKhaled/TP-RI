# streamlit run streamlitUI.py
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
from evaluation import (RECALL_POINTS, INDEX_DIR, K_DCG, K_PRF,
                        GAIN_BASELINE, SHORT_NAMES, BAR_COLOR, NEG_COLOR)
from metrics import (precision, recall, f1_score, precision_at_k, r_precision, reciprocal_rank,
                     average_precision, mean_average_precision, interpolated_precision_recall,
                     interpolated_map, dcg_at_k, ndcg_at_k)

st.set_page_config(page_title="Information Retrieval Practical Project", layout="wide")
NDCG = f"nDCG@{K_DCG}"
GAIN_N_QUERIES = 10  # gain (%) uses the first 10 queries of MED.QRY (I1-I10)
HILITE = "rgba(56, 132, 255, 0.16)"  # soft translucent blue, works in light and dark themes


# Loading docs and running models -------------------
def read_docs(path):
    """MED.ALL -> {doc_id: abstract text}"""
    docs, doc_id, in_text = {}, None, False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                doc_id, in_text = int(line.split()[1]), False
                docs[doc_id] = []
            elif line.startswith(".W"):
                in_text = True
            elif in_text:
                docs[doc_id].append(line.strip())
    return {d: " ".join(t).strip() for d, t in docs.items()}


def query_metrics(ranked, relevant):
    top, grades = ranked[:K_PRF], {d: 1 for d in relevant}
    _, interp = interpolated_precision_recall(ranked, relevant)
    found, precs, recs = 0, [], []
    for i, d in enumerate(ranked, 1):          # raw precision-recall points
        found += d in relevant
        precs.append(found / i)
        recs.append(found / len(relevant))
    metrics = {
        "Precision": precision(top, relevant),
        "Recall": recall(top, relevant),
        "F1-Score": f1_score(top, relevant),
        "P@5": precision_at_k(ranked, relevant, 5),
        "P@10": precision_at_k(ranked, relevant, 10),
        "AP": average_precision(ranked, relevant),
        "Interpolated AP": float(np.mean(interp)),
        "R-Precision": r_precision(ranked, relevant),
        "RR": reciprocal_rank(ranked, relevant),
        f"DCG@{K_DCG}": dcg_at_k(ranked, grades, K_DCG),
        NDCG: ndcg_at_k(ranked, grades, K_DCG),
    }
    return metrics, (recs, precs, interp)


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

    vsm, lsi = VSM(idx), LSI(idx, k=100)
    bir, bir_rel = BIR(idx, qrels, use_relevance=False), BIR(idx, qrels, use_relevance=True)
    ebir, ebir_rel = ExtendedBIR(idx, qrels, use_relevance=False), ExtendedBIR(idx, qrels, use_relevance=True)
    bm25 = BM25(idx, k1=1.2, b=0.75)
    lms = all_language_models(idx)
    ltr = LTR(idx, [vsm, lsi, bir, ebir, bm25] + lms, queries, qrels)
    models = [
        ("VSM (Cosine)", vsm), ("LSI (k=100)", lsi),
        ("BIR without relevance", bir), ("BIR with relevance", bir_rel),
        ("Extended BIR without relevance", ebir), ("Extended BIR with relevance", ebir_rel),
        ("BM25 (k1=1.2, b=0.75)", bm25),
        ("LM - MLE", lms[0]), ("LM - Add-1 (Laplace)", lms[1]),
        ("LM - Jelinek-Mercer (lambda=0.2)", lms[2]), ("LM - Dirichlet", lms[3]),
        ("LTR (Ranking SVM)", ltr),
    ]

    rows, scores, curves, rankings = [], {}, {}, {}
    rel_sets = {q: qrels[q] & collection for q in qids}
    for qid in qids:
        terms = preprocess(queries[qid])
        for name, m in models:
            sc = m.score(terms, qid=qid)
            ranked = [d for d, _ in rank_docs(idx, sc)]
            metrics, curves[(name, qid)] = query_metrics(ranked, rel_sets[qid])
            rows.append({"Model": name, "Query": qid, **metrics})
            scores[(name, qid)], rankings[(name, qid)] = sc, ranked

    per_query = pd.DataFrame(rows)
    metric_cols = [c for c in per_query.columns if c not in ("Model", "Query")]
    summary = (per_query.groupby("Model", sort=False)[metric_cols].mean()
               .rename(columns={"AP": "MAP", "Interpolated AP": "Interpolated MAP"}))

    mean_interp = {}
    for name, _ in models:
        results = {q: rankings[(name, q)] for q in qids}
        summary.loc[name, "MAP"] = mean_average_precision(results, rel_sets)
        mean_interp[name] = interpolated_map(results, rel_sets)
        summary.loc[name, "Interpolated MAP"] = np.mean(mean_interp[name])

    first = [q for q in qids if q <= GAIN_N_QUERIES]  # I1 - I10
    ndcg_first = per_query[per_query["Query"].isin(first)].groupby("Model", sort=False)[NDCG].mean()
    base = ndcg_first[GAIN_BASELINE]
    gain = pd.DataFrame({
        f"Mean {NDCG} (first {len(first)} queries)": ndcg_first,
        f"Gain (%) vs {GAIN_BASELINE}": (ndcg_first - base) / base * 100 if base > 0 else np.nan,
    })

    return dict(idx=idx, queries=queries, qrels=qrels, docs=docs, qids=qids,
                model_names=[n for n, _ in models], per_query=per_query,
                summary=summary, gain=gain, scores=scores, curves=curves, mean_interp=mean_interp)


# Plotting -----------------------
def bar_chart(values, title, fmt="{:.3f}", signed=False):
    values = values.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([SHORT_NAMES.get(n, n) for n in values.index], values.values.astype(float),
            color=[NEG_COLOR if signed and v < 0 else BAR_COLOR for v in values], zorder=3)
    ax.bar_label(ax.containers[0], labels=[fmt.format(v) for v in values], padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.margins(x=0.12)
    ax.xaxis.grid(True, color="#e3e3e3", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if signed:
        ax.axvline(0, color="#888888", linewidth=0.9)
    ax.set_title(title, loc="left", fontsize=13)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def curve_chart(series, title, ylabel, points=False):
    colors = plt.get_cmap("tab20").colors
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, (x, y)) in enumerate(series.items()):
        ax.plot(x, y, label=SHORT_NAMES.get(name, name), color=colors[i % 20],
                linestyle=["-", "--", "-.", ":"][(i // 10) % 4], linewidth=1.8,
                marker="o" if points else None, markersize=3)
    ax.set(xlabel="Recall", ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.05))
    ax.grid(alpha=0.3)
    ax.set_title(title, loc="left", fontsize=12)
    if series:
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def metrics_table(df):
    st.dataframe(df.style.format("{:.3f}").highlight_max(axis=0, color=HILITE), use_container_width=True)


# DATA LOADING ------------------------------------------------
st.title("Information Retrieval Practical Project")

try:
    D = load_all()
except FileNotFoundError as e:
    st.error(f"File not found: {e.filename}. Run `python indexing.py` first and start the app "
             "from the project root (the folder containing `documents/` and `data/`).")
    st.stop()

idx, docs, qids, queries = D["idx"], D["docs"], D["qids"], D["queries"]
model_names, per_query, summary, gain, curves, mean_interp = (
    D["model_names"], D["per_query"], D["summary"], D["gain"], D["curves"], D["mean_interp"])

# Sidebar: page navigation, query selection --------------------
PAGES = ["Model Results", "All Models - this query", "All Models - all query", "Precision-Recall curves"]
page = st.sidebar.radio("Navigation", PAGES)

if page != "All Models - all query":
    st.sidebar.divider()
    qid = st.sidebar.selectbox("Query (MED.QRY)", qids,
                               format_func=lambda q: f"Q{q} - {queries[q][:45]}...")
    relevant = D["qrels"][qid] & set(idx.doc_ids)
    terms = preprocess(queries[qid])
    with st.sidebar.expander("Query details", expanded=True):
        st.write(queries[qid])
        st.caption("Processed terms (stop words removed, Porter stemming)")
        st.code(" ".join(terms) or "(empty)")
        st.metric("Relevant documents (MED.REL)", len(relevant))

st.header(page)

# Pages ----------------------------------------
if page == "Model Results":
    c1, c2 = st.columns([2, 1])
    model = c1.selectbox("Model", model_names)
    top_k = c2.slider("Documents to display", 5, 50, 20)

    row = per_query[(per_query["Model"] == model) & (per_query["Query"] == qid)].iloc[0]
    shown = ["Precision", "Recall", "F1-Score", "P@5", "P@10",
             "AP", "R-Precision", "RR", f"DCG@{K_DCG}", NDCG]
    labels = {"AP": "Average precision", "RR": "Reciprocal rank"}
    for start in (0, 5):
        for col, key in zip(st.columns(5), shown[start:start + 5]):
            col.metric(labels.get(key, key), f"{row[key]:.3f}")

    ranked = rank_docs(idx, D["scores"][(model, qid)], top_k=top_k)
    table = pd.DataFrame({
        "Rank": range(1, len(ranked) + 1),
        "Doc": [d for d, _ in ranked],
        "Score": [round(s, 4) for _, s in ranked],
        "Relevant": ["yes" if d in relevant else "no" for d, _ in ranked],
        "Abstract": [docs.get(d, "")[:230] + ("..." if len(docs.get(d, "")) > 230 else "") for d, _ in ranked],
    })
    st.dataframe(table.style.apply(
        lambda r: [f"background-color: {HILITE}" if r["Relevant"] == "yes" else ""] * len(r), axis=1),
        hide_index=True, use_container_width=True)

    with st.expander("Read a full document"):
        pick = st.selectbox("Document", [d for d, _ in ranked])
        st.write(docs.get(pick, ""))

elif page == "All Models - this query":
    st.subheader(f"All models on Q{qid}")
    q_table = per_query[per_query["Query"] == qid].set_index("Model").drop(columns="Query")
    metrics_table(q_table)
    metric = st.selectbox("Metric to plot", list(q_table.columns), index=list(q_table.columns).index(NDCG))
    bar_chart(q_table[metric], f"{metric} - Q{qid}")

elif page == "All Models - all query":
    st.subheader(f"Mean over the {len(qids)} queries")
    metrics_table(summary)
    metric = st.selectbox("Metric to plot", list(summary.columns), index=list(summary.columns).index("MAP"))
    bar_chart(summary[metric], metric)

    st.subheader(f"Gain (%) on {NDCG} - first {GAIN_N_QUERIES} queries (I1-I{GAIN_N_QUERIES})")
    st.dataframe(gain.style.format("{:.3f}"), use_container_width=True)
    bar_chart(gain.iloc[:, 1], f"Gain (%) vs {GAIN_BASELINE}", fmt="{:+.1f}%", signed=True)

else:  # Precision-Recall curves
    defaults = [m for m in ("VSM (Cosine)", "BM25 (k1=1.2, b=0.75)", "LM - Dirichlet", "LTR (Ranking SVM)")
                if m in model_names]
    chosen = st.multiselect("Models to compare", model_names, default=defaults)

    st.subheader(f"Query Q{qid}")
    left, right = st.columns(2)
    with left:
        curve_chart({m: curves[(m, qid)][:2] for m in chosen}, "Precision-Recall curve", "Precision")
    with right:
        curve_chart({m: (RECALL_POINTS, curves[(m, qid)][2]) for m in chosen},
                    "Interpolated Precision-Recall (11 points)", "Interpolated precision", points=True)

    st.subheader(f"Mean over the {len(qids)} queries")
    mean_raw = {m: tuple(np.mean([curves[(m, q)][i] for q in qids], axis=0) for i in (0, 1)) for m in chosen}
    mean_interp_curves = {m: (RECALL_POINTS, mean_interp[m]) for m in chosen}
    left, right = st.columns(2)
    with left:
        curve_chart(mean_raw, "Mean Precision-Recall curve", "Precision")
    with right:
        curve_chart(mean_interp_curves, "Mean interpolated Precision-Recall", "Interpolated precision", points=True)