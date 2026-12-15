# implementation of metrics for our project

# PRECISION - RECALL - F1
def precision(retrieved, relevant):
    if not retrieved:
        return 0.0
    relevant_retrieved = sum(
        1 for doc in retrieved if doc in relevant
    )
    return relevant_retrieved / len(retrieved)

def recall(retrieved, relevant):
    if not relevant:
        return 0.0
    relevant_retrieved = sum(
        1 for doc in retrieved if doc in relevant
    )
    return relevant_retrieved / len(relevant)

def f1_score(retrieved, relevant):
    p = precision(retrieved, relevant)
    r = recall(retrieved, relevant)

    if p + r == 0:
        return 0.0

    return 2 * (p * r) / (p + r)

# Interpolated precision + recall
def interpolated_precision_recall(retrieved, relevant):
    precisions, recalls = [], []
    found = 0

    for i, doc in enumerate(retrieved, 1):
        if doc in relevant:
            found += 1
        precisions.append(found / i)
        recalls.append(found / len(relevant) if relevant else 0)

    levels = [i / 10 for i in range(11)]

    interpolated = [
        max((p for p, r in zip(precisions, recalls) if r >= level), default=0)
        for level in levels
    ]

    return levels, interpolated

# Mean Average Precision MAP
def average_precision(retrieved, relevant):
    if not relevant:
        return 0.0

    relevant_found = 0
    precision_sum = 0.0

    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            relevant_found += 1
            precision_sum += relevant_found / i

    return precision_sum / len(relevant)
def mean_average_precision(results, relevance):
    aps = []

    for query_id, retrieved in results.items():
        relevant = relevance.get(query_id, set())

        aps.append(
            average_precision(retrieved, relevant)
        )

    if not aps:
        return 0.0

    return sum(aps) / len(aps)

def interpolated_map(results, relevance):
    all_interpolated = []

    for query_id, retrieved in results.items():
        relevant = relevance.get(query_id, set())

        _, interpolated = interpolated_precision_recall(
            retrieved, relevant
        )

        all_interpolated.append(interpolated)

    if not all_interpolated:
        return 0.0

    return [
        sum(values) / len(values)
        for values in zip(*all_interpolated)
    ]


# Precision@K  (K = 5, 10)
def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("K must be positive")

    top_k = retrieved[:k]

    relevant_found = sum(
        1 for doc in top_k if doc in relevant
    )

    return relevant_found / k

# R PRECISION R = # of relevant documents per query (from MED.REL)
def r_precision(retrieved, relevant):
    R = len(relevant)

    if R == 0:
        return 0.0

    return precision_at_k(retrieved, relevant, R)

# Reciprocal Rank (RR)
def reciprocal_rank(retrieved, relevant):
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1 / rank

    return 0.0

# Discounted Cumulative Gain (Use a cutoff : DCG@20)
import math
def dcg_at_k(retrieved, relevance, k=20):
    dcg = 0.0

    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevance.get(doc, 0)

        dcg += (2**rel - 1) / math.log2(i + 1)

    return dcg

# Normalized DCG (nDCG) (Use a cutoff : nDCG@20)
def ndcg_at_k(retrieved, relevance, k=20):
    dcg = dcg_at_k(retrieved, relevance, k)

    ideal_relevance = sorted(
        relevance.values(),
        reverse=True
    )[:k]

    idcg = sum(
        (2**rel - 1) / math.log2(i + 1)
        for i, rel in enumerate(ideal_relevance, start=1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg

# Gain (%) 
def gain_percentage(retrieved, relevant):
    return recall(retrieved, relevant) * 100

def precision_recall_curve(retrieved, relevant):
    import matplotlib.pyplot as plt

    precisions, recalls = [], []
    found = 0

    for i, doc in enumerate(retrieved, 1):
        if doc in relevant:
            found += 1
        precisions.append(found / i)
        recalls.append(found / len(relevant) if relevant else 0)

    plt.plot(recalls, precisions, marker="o")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid()
    plt.show()

    return precisions, recalls


def plot_interpolated_precision_recall(retrieved, relevant):
    import matplotlib.pyplot as plt

    levels, interpolated = interpolated_precision_recall(retrieved, relevant)

    plt.plot(levels, interpolated, marker="o")
    plt.xlabel("Recall")
    plt.ylabel("Interpolated Precision")
    plt.title("Interpolated Precision-Recall Curve")
    plt.xticks(levels)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid()
    plt.show()

    return levels, interpolated


def plot_interpolated_map(results, relevance):
    import matplotlib.pyplot as plt

    levels, interpolated = interpolated_map(results, relevance)

    plt.plot(levels, interpolated, marker="o")
    plt.xlabel("Recall")
    plt.ylabel("Mean Interpolated Precision")
    plt.title("Interpolated Mean Average Precision")
    plt.xticks(levels)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid()
    plt.show()

    return levels, interpolated