
# Projet RI - 4. Indexing and Preprocessing ------------------
import math
import os
from collections import Counter
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
import metrics

nltk.download("stopwords", quiet=True)


MED_ALL = os.path.join("documents", "MED.ALL")
output_folder = os.path.join("data")

# ------------------------------------------------------------------
# 1. Read the collection (MED.ALL format: ".I <id>" then ".W" + text)
# ------------------------------------------------------------------
def read_med_all(path):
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

# 
tokenizer = RegexpTokenizer(
    r'(?:[A-Za-z]\.)+'                 # abbreviation
    r'|[A-Za-z]+[\-@]\d+(?:\.\d+)?'    # words with nums
    r'|\d+(?:[\.\,\-]\d+)*%?'          # numbers  
    r'|[A-Za-z]+'                      # normal words
)
STOP = set(stopwords.words("english"))
porter = PorterStemmer()

def preprocess(text):
    terms = tokenizer.tokenize(text)
    terms = [t for t in terms if t.lower() not in STOP]
    return [porter.stem(t) for t in terms]

# Indexation ---------------------
docs = read_med_all(MED_ALL)
N = len(docs)
print("Documents read:", N)

# Frequencies per document
freqs = {d: Counter(preprocess(txt)) for d, txt in docs.items()}

# n_t : number of documents containing term t
nt = Counter()
for c in freqs.values():
    nt.update(c.keys())

# TF-IDF 
weights = metrics.tf_idf(freqs, nt, N)


# Descriptor file:  <Document number> <Term> <Frequency> <Weight>
with open(os.path.join(output_folder, "DocTerm_Porter.txt"), "w", encoding="utf-8") as f:
    for d in sorted(freqs):
        for t in sorted(freqs[d]):
            f.write(f"{d} {t} {freqs[d][t]} {weights[d][t]:.4f}\n")


# Inverted index:  <Term> <Document number> <Frequency> <Weight>
inverted = {}
for d in freqs:
    for t, fr in freqs[d].items():
        inverted.setdefault(t, []).append((d, fr, weights[d][t]))

with open(os.path.join(output_folder, "InvertedIndex_Porter.txt"), "w", encoding="utf-8") as f:
    for t in sorted(inverted):
        for d, fr, w in sorted(inverted[t]):
            f.write(f"{t} {d} {fr} {w:.4f}\n")


# Document-Term matrix (rows = docs, cols = terms)
doc_ids = sorted(freqs)
vocab = sorted(nt)
t_index = {t: i for i, t in enumerate(vocab)}
d_index = {d: i for i, d in enumerate(doc_ids)}

TF = np.zeros((len(doc_ids), len(vocab)), dtype=np.float32)
TFIDF = np.zeros_like(TF)
for d in doc_ids:
    for t, fr in freqs[d].items():
        TF[d_index[d], t_index[t]] = fr
        TFIDF[d_index[d], t_index[t]] = weights[d][t]

print("Vocabulary size:", len(vocab))
print("Matrix shape:", TFIDF.shape)
print("TF-IDF range:", TFIDF[TFIDF > 0].min(), "->", TFIDF.max())

np.save(os.path.join(output_folder, "TF_matrix.npy"), TF)
np.save(os.path.join(output_folder, "TFIDF_matrix.npy"), TFIDF)