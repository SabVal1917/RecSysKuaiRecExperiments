"""Модель связи между исходной статьей и кандидатом."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import normalize


PAIR_FEATURES = ['graph_cosine', 'lsa_cosine', 'title_cosine', 'source_pop',
                 'item_pop', 'source_rate', 'item_rate', 'length_diff']


class PairFeatures:
    def __init__(self, text, graph_embeddings, history, n_items):
        self.text = text
        self.graph = normalize(graph_embeddings).astype(np.float32)
        h = history[history.item_idx >= 0]
        self.views = np.bincount(h.item_idx, minlength=n_items).astype(np.float32)
        self.likes = np.bincount(h.loc[h.label == 1, 'item_idx'], minlength=n_items).astype(np.float32)
        prior = h.label.mean()
        self.rates = (self.likes + 20 * prior) / (self.views + 20)

    def transform(self, left, right, batch_size=20000):
        left = np.asarray(left, dtype=np.int32)
        right = np.asarray(right, dtype=np.int32)
        result = np.empty((len(left), len(PAIR_FEATURES)), dtype=np.float32)
        for start in range(0, len(left), batch_size):
            a = left[start:start + batch_size]
            b = right[start:start + batch_size]
            result[start:start + len(a)] = np.column_stack([
                np.einsum('ij,ij->i', self.graph[a], self.graph[b]),
                np.einsum('ij,ij->i', self.text.embeddings[a], self.text.embeddings[b]),
                self.text.title_similarity(a, b),
                np.log1p(self.likes[a]), np.log1p(self.likes[b]),
                self.rates[a], self.rates[b],
                np.abs(self.text.lengths[a] - self.text.lengths[b]),
            ])
        return pd.DataFrame(result, columns=PAIR_FEATURES)


def make_booster(n_estimators=150, num_leaves=15, seed=42):
    return LGBMClassifier(
        n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=0.05,
        min_child_samples=80, reg_lambda=2.0, colsample_bytree=1.0,
        random_state=seed, n_jobs=4, verbosity=-1,
        deterministic=True, force_col_wise=True,
    )


def pair_partition(pairs, n_items, seed=42):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_items)
    item_fold = np.empty(n_items, dtype=np.int8)
    first, second = int(0.7 * n_items), int(0.85 * n_items)
    item_fold[order[:first]] = 0
    item_fold[order[first:second]] = 1
    item_fold[order[second:]] = 2
    a, b = item_fold[pairs.source], item_fold[pairs.item]
    return np.where(a == b, a, -1)


def classification_metrics(labels, scores, threshold=0.5):
    predicted = scores >= threshold
    both = len(np.unique(labels)) == 2
    return {
        'pairs': len(labels), 'positive_rate': float(np.mean(labels)),
        'ROC_AUC': roc_auc_score(labels, scores) if both else np.nan,
        'AP': average_precision_score(labels, scores) if np.any(labels) else np.nan,
        'Precision': precision_score(labels, predicted, zero_division=0),
        'Recall': recall_score(labels, predicted, zero_division=0),
        'F1': f1_score(labels, predicted, zero_division=0),
    }
