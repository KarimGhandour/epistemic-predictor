"""Lexical control on deterministic public serializations, no private text."""

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from .learning import BR, SPACE, N, prefix_index, ridge


def documents():
    for length in range(1, N + 1):
        for i in range(0, len(SPACE.bits), int(np.prod(BR[length:]))):
            words = []
            for j in range(length):
                tag = ("distinct", "first", "unknown")[SPACE.lineage[i, j]]
                words.extend(["report", str(j), tag, "says", ("no", "yes")[SPACE.bits[i, j]]])
            yield Counter([(w,) for w in words] + list(zip(words, words[1:], strict=False)))


def text_scores(train, y):
    idx = prefix_index(train).ravel()
    docs = list(documents())
    df = Counter()
    for i in idx:
        df.update(docs[i].keys())
    vocab = {x: j for j, x in enumerate(sorted(df))}
    rows = []
    cols = []
    vals = []
    for i, d in enumerate(docs):
        for word, n in d.items():
            if word in vocab:
                rows.append(i)
                cols.append(vocab[word])
                vals.append(n * (1 + np.log((1 + len(idx)) / (1 + df[word]))))
    x = csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)))
    x = x.multiply(1 / np.sqrt(x.multiply(x).sum(axis=1))).tocsr()
    return expit(x @ ridge(x[idx], np.repeat(y, N)))
