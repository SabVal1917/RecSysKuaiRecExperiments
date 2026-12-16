"""Оценка списков с одинаковыми целями для всех моделей."""

import numpy as np
import pandas as pd


def history_sets(frames, n_users):
    seen = [set() for _ in range(n_users)]
    for frame in frames:
        for user, item in frame.loc[frame.item_idx >= 0, ['user_idx', 'item_idx']].itertuples(index=False, name=None):
            seen[user].add(item)
    return seen


def select_anchors(history, n_users, max_anchors=20, seed=42):
    positives = history[(history.item_idx >= 0) & (history.label == 1)]
    anchors = [np.empty(0, dtype=np.int32) for _ in range(n_users)]
    for user, group in positives.groupby('user_idx', sort=True):
        items = np.sort(group.item_idx.unique())
        if len(items) > max_anchors:
            items = np.sort(np.random.default_rng(seed + int(user)).choice(items, max_anchors, replace=False))
        anchors[user] = items.astype(np.int32)
    return anchors


def evaluation_targets(holdout, seen, anchors):
    positive = holdout[holdout.label == 1]
    targets = {}
    counts = dict(users_total=len(anchors), positive_total=len(positive),
                  positive_outside_catalog=0, positive_seen=0, positive_without_history=0,
                  unique_positive_items_total=positive.item_id.nunique() if 'item_id' in positive else positive.item_idx.nunique(),
                  unique_positive_items_outside_catalog=positive.loc[positive.item_idx < 0, 'item_id'].nunique() if 'item_id' in positive else 0)
    for user, item in positive[['user_idx', 'item_idx']].itertuples(index=False, name=None):
        if item < 0:
            counts['positive_outside_catalog'] += 1
        elif item in seen[user]:
            counts['positive_seen'] += 1
        elif not len(anchors[user]):
            counts['positive_without_history'] += 1
        else:
            targets.setdefault(user, set()).add(item)
    counts.update(users_evaluated=len(targets), users_excluded=len(anchors) - len(targets),
                  positive_evaluated=sum(map(len, targets.values())),
                  unique_target_items=len(set().union(*targets.values())) if targets else 0)
    return targets, counts


def ndcg_at_k(items, relevant, k=10):
    if not relevant:
        return 0.0
    items = np.asarray(items)[:k]
    gains = np.isin(items, list(relevant)) / np.log2(np.arange(2, len(items) + 2))
    ideal = np.sum(1 / np.log2(np.arange(2, min(k, len(relevant)) + 2)))
    return float(gains.sum() / ideal)


def ranking_metrics(recommendations, targets, k=10):
    rows = []
    for user, relevant in targets.items():
        items = recommendations.get(user, np.empty(0, dtype=np.int32))[:k]
        rows.append((user, ndcg_at_k(items, relevant, k), len(set(items) & relevant) / len(relevant)))
    if not rows:
        raise ValueError('No evaluable users')
    per_user = pd.DataFrame(rows, columns=['user_idx', f'NDCG@{k}', f'Recall@{k}'])
    return {f'NDCG@{k}': per_user[f'NDCG@{k}'].mean(),
            f'Recall@{k}': per_user[f'Recall@{k}'].mean(), 'users': len(rows)}, per_user


def recommendations_from_frame(frame, score, k=10):
    ordered = frame.sort_values(['user_idx', score, 'item'], ascending=[True, False, True])
    return {int(u): g.item.to_numpy()[:k] for u, g in ordered.groupby('user_idx', sort=False)}


def popularity_recommendations(likes, seen, users, k=10):
    order = np.lexsort((np.arange(len(likes)), -likes))
    return {u: np.array([i for i in order if i not in seen[u]][:k], dtype=np.int32) for u in users}


def grouped_ndcg(observations, scores, k=10):
    frame = observations[['user_idx', 'source', 'item', 'label']].copy()
    frame['score'] = scores
    rows = []
    for (user, source), group in frame.groupby(['user_idx', 'source'], sort=False):
        relevant = set(group.loc[group.label == 1, 'item'])
        if not relevant:
            continue
        ordered = group.sort_values(['score', 'item'], ascending=[False, True])
        rows.append((user, source, ndcg_at_k(ordered.item.to_numpy(), relevant, k), len(group)))
    result = pd.DataFrame(rows, columns=['user_idx', 'source', f'NDCG@{k}', 'rated_candidates'])
    return {f'NDCG@{k}': result[f'NDCG@{k}'].mean(), 'groups': len(result),
            'mean_rated_candidates': result.rated_candidates.mean(),
            'groups_without_positive': frame.groupby(['user_idx', 'source']).ngroups - len(result)}, result


def bootstrap_difference(first, second, metric='NDCG@10', seed=42, n_bootstrap=1000):
    a = first.set_index('user_idx')[metric].sort_index()
    b = second.set_index('user_idx')[metric].sort_index()
    if not a.index.equals(b.index):
        raise ValueError('Bootstrap requires the same users')
    delta = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(n_bootstrap)])
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(delta=delta.mean(), ci_low=low, ci_high=high)
