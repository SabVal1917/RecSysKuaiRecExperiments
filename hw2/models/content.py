"""Текстовые признаки и кандидаты для i2i."""

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class TextFeatures:
    def __init__(self, n_components=64, max_features=30000, seed=42):
        self.n_components = n_components
        self.max_features = max_features
        self.seed = seed

    def fit(self, catalog):
        self.body_vectorizer = TfidfVectorizer(
            min_df=3, max_df=0.5, max_features=self.max_features,
            sublinear_tf=True, dtype=np.float32,
            token_pattern=r"(?u)\b[а-яёa-z]{3,}\b",
        )
        self.body = self.body_vectorizer.fit_transform(catalog.content.fillna(''))
        self.title_vectorizer = TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3, 5), min_df=3,
            max_features=20000, sublinear_tf=True, dtype=np.float32,
        )
        self.title = self.title_vectorizer.fit_transform(catalog.title.fillna(''))
        self.svd = TruncatedSVD(
            n_components=min(self.n_components, self.body.shape[1] - 1),
            random_state=self.seed,
        )
        self.embeddings = normalize(self.svd.fit_transform(self.body)).astype(np.float32)
        self.lengths = np.log1p(catalog.content.fillna('').str.len().to_numpy())
        return self

    def lexical_similarity(self, left, right):
        return np.asarray(self.body[left].multiply(self.body[right]).sum(axis=1)).ravel()

    def title_similarity(self, left, right):
        return np.asarray(self.title[left].multiply(self.title[right]).sum(axis=1)).ravel()


def nearest_lists(embeddings, k=60, batch_size=256):
    vectors = normalize(embeddings).astype(np.float32)
    n = len(vectors)
    k = min(k, n - 1)
    result = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        scores = vectors[start:stop] @ vectors.T
        scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        for row, candidates in enumerate(indices):
            order = np.lexsort((candidates, -scores[row, candidates]))
            result[start + row] = candidates[order]
    return result


def build_i2i(graph_embeddings, text_embeddings, k=100, per_model=60):
    graph = nearest_lists(graph_embeddings, per_model)
    text = nearest_lists(text_embeddings, per_model)
    records = []
    for source in range(len(graph)):
        scores = {}
        for neighbors in (graph[source], text[source]):
            for rank, item in enumerate(neighbors):
                scores[int(item)] = scores.get(int(item), 0.0) + 1 / (60 + rank + 1)
        ordered = sorted(scores, key=lambda item: (-scores[item], item))[:k]
        records.extend((source, item, scores[item]) for item in ordered)
    return pd.DataFrame(records, columns=['source', 'item', 'retrieval_score']).astype(
        {'source': 'int32', 'item': 'int32', 'retrieval_score': 'float32'}
    )


def clean_title(text, limit=100):
    text = re.sub(r'[\u2010-\u2015\u2212]', '-', str(text))
    text = text.translate(str.maketrans({'«': '"', '»': '"', '“': '"', '”': '"', '…': '...'}))
    text = ''.join(c for c in text if ord(c) < 128 or 'А' <= c <= 'я' or c in 'Ёё№')
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + '...'
