"""Обучение аттрактивности и сборка пользовательских кандидатов."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize


USER_FEATURES = ['max_relevance', 'mean_relevance', 'source_count',
                 'max_graph', 'mean_graph', 'max_text', 'mean_text',
                 'item_pop', 'item_rate', 'user_graph', 'user_text',
                 'history_size', 'history_rate']


class CandidateBuilder:
    def __init__(self, pairs, pair_features, anchors, feature_builder, graph, history, threshold):
        self.pairs = pairs.reset_index(drop=True)
        self.features = pair_features
        self.anchors = anchors
        self.feature_builder = feature_builder
        self.threshold = threshold
        n_items = len(feature_builder.likes)
        self.offsets = np.r_[0, np.cumsum(np.bincount(self.pairs.source, minlength=n_items))]
        if not self.pairs.source.is_monotonic_increasing:
            raise ValueError('Pairs must be sorted by source')
        self.items = self.pairs.item.to_numpy()
        self.relevance = self.pairs.relevance.to_numpy()
        self.graph_scores = pair_features.graph_cosine.to_numpy()
        self.text_scores = pair_features.lsa_cosine.to_numpy()
        self.attractiveness = np.zeros(len(pairs), dtype=np.float32)
        self.graph_users = graph.user_factors_
        self.graph_items = graph.item_factors_
        embeddings = feature_builder.text.embeddings
        self.profiles = np.array([embeddings[a].mean(axis=0) if len(a) else np.zeros(embeddings.shape[1])
                                  for a in anchors], dtype=np.float32)
        self.profiles = normalize(self.profiles)
        self.history_size = np.zeros(len(anchors), dtype=np.float32)
        self.history_rate = np.zeros(len(anchors), dtype=np.float32)
        for user, group in history.groupby('user_idx'):
            self.history_size[user] = np.log1p(len(group))
            self.history_rate[user] = group.label.mean()

    def pair_indices(self, user, filtered=True):
        parts = [np.arange(self.offsets[a], self.offsets[a + 1]) for a in self.anchors[user]]
        indices = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        if filtered:
            indices = indices[self.relevance[indices] >= self.threshold]
        return indices

    def observations(self, holdout):
        rows = []
        for user, group in holdout[holdout.item_idx >= 0].groupby('user_idx', sort=True):
            labels = np.full(len(self.feature_builder.likes), -1, dtype=np.int8)
            labels[group.item_idx] = group.label
            indices = self.pair_indices(user)
            indices = indices[labels[self.items[indices]] >= 0]
            if len(indices):
                rows.append(pd.DataFrame(dict(user_idx=np.full(len(indices), user, dtype=np.int32),
                                              source=self.pairs.source.to_numpy()[indices],
                                              item=self.items[indices], pair_idx=indices,
                                              label=labels[self.items[indices]])))
        if not rows:
            raise ValueError('No rated pairs in filtered lists')
        return pd.concat(rows, ignore_index=True)

    def build(self, seen, users=None, filtered=True, limit=200):
        records = []
        users = range(len(self.anchors)) if users is None else users
        for user in users:
            indices = self.pair_indices(user, filtered)
            if seen[user]:
                indices = indices[~np.isin(self.items[indices], list(seen[user]))]
            if not len(indices):
                continue
            items, inverse, count = np.unique(self.items[indices], return_inverse=True, return_counts=True)
            n = len(items)
            maximums, means = [], []
            for values in [self.relevance, self.graph_scores, self.text_scores]:
                maximum = np.full(n, -np.inf, dtype=np.float32)
                np.maximum.at(maximum, inverse, values[indices])
                maximums.append(maximum)
                means.append(np.bincount(inverse, weights=values[indices], minlength=n) / count)
            attr = np.zeros(n, dtype=np.float32)
            np.maximum.at(attr, inverse, self.attractiveness[indices])
            chosen = np.lexsort((items, -maximums[0]))[:limit]
            features = np.column_stack([
                maximums[0], means[0], count,
                maximums[1], means[1], maximums[2], means[2],
                np.log1p(self.feature_builder.likes[items]), self.feature_builder.rates[items],
                self.graph_items[items] @ self.graph_users[user],
                self.feature_builder.text.embeddings[items] @ self.profiles[user],
                np.full(n, self.history_size[user]), np.full(n, self.history_rate[user]),
            ])[chosen].astype(np.float32)
            frame = pd.DataFrame(features, columns=USER_FEATURES)
            frame.insert(0, 'item', items[chosen])
            frame.insert(0, 'user_idx', np.full(len(chosen), user, dtype=np.int32))
            frame['attractiveness'] = attr[chosen]
            records.append(frame)
        columns = ['user_idx', 'item'] + USER_FEATURES + ['attractiveness']
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=columns)


def labeled_candidates(candidates, holdout):
    labels = holdout.loc[holdout.item_idx >= 0, ['user_idx', 'item_idx', 'label']].rename(columns={'item_idx': 'item'})
    return candidates.merge(labels, on=['user_idx', 'item'], how='inner', validate='one_to_one')
