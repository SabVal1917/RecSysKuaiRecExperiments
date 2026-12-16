"""Подвыборка Дзена и разбиение без использования тестовых оценок."""

import csv
import gzip
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def _rows(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def _ratings(text):
    values = json.loads(text.replace("'", '"'))
    if any(type(value) is not int or value not in (0, 1) for value in values.values()):
        raise ValueError('Ratings must contain integer labels 0 or 1')
    return [(int(item), label) for item, label in values.items()]


def _frame(rows, item_index):
    frame = pd.DataFrame(rows, columns=['user_idx', 'item_id', 'label']).astype(
        {'user_idx': 'int32', 'item_id': 'int64', 'label': 'int8'}
    )
    frame['item_idx'] = frame.item_id.map(item_index).fillna(-1).astype('int32')
    return frame


def _counts(frame):
    return {'users': frame.user_idx.nunique(), 'items': frame.item_id.nunique(),
            'interactions': len(frame), 'positive': int(frame.label.sum()),
            'negative': int((frame.label == 0).sum())}


def prepare_data(raw_dir, cache_dir, n_users=4000, seed=42, max_items=10000,
                 min_train=60, min_positive=10, content_chars=4000):
    """Сохраняет исходный test и строит каталог только по history."""
    if min(n_users, max_items, min_train, content_chars) < 1:
        raise ValueError('Sample sizes must be positive')
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    paths = [raw_dir / 'user_ratings.gz', raw_dir / 'item_meta.gz']
    params = dict(n_users=n_users, seed=seed, max_items=max_items,
                  min_train=min_train, min_positive=min_positive, content_chars=content_chars)
    signature = dict(version=1, params=params,
                     files=[(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / 'prepared.pkl.gz'
    if cache_path.exists():
        with gzip.open(cache_path, 'rb') as stream:
            cached = pickle.load(stream)
        if cached['signature'] == signature:
            return cached['result']

    rng = np.random.default_rng(seed)
    sample, train_items, test_items = [], set(), set()
    stats = Counter()
    for row in _rows(paths[0]):
        train, test = _ratings(row['trainRatings']), _ratings(row['testRatings'])
        train_positive, test_positive = sum(v for _, v in train), sum(v for _, v in test)
        stats['users'] += 1
        stats['train_interactions'] += len(train)
        stats['test_interactions'] += len(test)
        stats['train_positive'] += train_positive
        stats['test_positive'] += test_positive
        train_items.update(i for i, _ in train)
        test_items.update(i for i, _ in test)
        if len(train) < min_train or train_positive < min_positive:
            continue
        stats['eligible_users'] += 1
        record = (str(row['userId']), train, test)
        if len(sample) < n_users:
            sample.append(record)
        else:
            position = int(rng.integers(stats['eligible_users']))
            if position < n_users:
                sample[position] = record
    if not sample:
        raise ValueError('No eligible users')
    stats.update(train_items=len(train_items), test_items=len(test_items),
                 all_items=len(train_items | test_items),
                 train_negative=stats['train_interactions'] - stats['train_positive'],
                 test_negative=stats['test_interactions'] - stats['test_positive'])
    del train_items, test_items
    sample.sort(key=lambda row: row[0])
    users = [row[0] for row in sample]
    splits = {name: [] for name in ['history', 'fit', 'validation', 'test']}
    train_rows, user_stats, positive_counts = [], [], Counter()
    for user_idx, (user_id, train, test) in enumerate(sample):
        pairs = sorted(train)
        user_seed = int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8], 'little')
        user_rng = np.random.default_rng(np.random.SeedSequence([seed, user_seed]))
        order = user_rng.permutation(len(pairs))
        a, b = int(len(pairs) * 0.6), int(len(pairs) * 0.8)
        for name, indices in [('history', order[:a]), ('fit', order[a:b]), ('validation', order[b:])]:
            selected = [pairs[int(i)] for i in indices]
            splits[name].extend((user_idx, item, label) for item, label in selected)
            if name == 'history':
                positive_counts.update(item for item, label in selected if label == 1)
        splits['test'].extend((user_idx, item, label) for item, label in sorted(test))
        train_rows.extend((user_idx, item, label) for item, label in pairs)
        user_stats.append(dict(user_idx=user_idx, train_interactions=len(train),
                               train_positive=sum(v for _, v in train),
                               test_interactions=len(test), test_positive=sum(v for _, v in test)))

    metadata, metadata_ids = {}, set()
    for row in _rows(paths[1]):
        item = int(row['itemId'])
        metadata_ids.add(item)
        stats['metadata_rows'] += 1
        if item in positive_counts and item not in metadata:
            metadata[item] = (row.get('title') or '', (row.get('content') or '')[:content_chars])
    eligible = positive_counts.keys() & metadata_ids
    catalog_ids = sorted(eligible, key=lambda item: (-positive_counts[item], item))[:max_items]
    if not catalog_ids:
        raise ValueError('No catalog items')
    item_index = {item: i for i, item in enumerate(catalog_ids)}
    catalog = pd.DataFrame([(i, item, *metadata[item], positive_counts[item])
                            for i, item in enumerate(catalog_ids)],
                           columns=['item_idx', 'item_id', 'title', 'content', 'history_positive_count'])
    stats.update(metadata_items=len(metadata_ids), positive_history_items=len(positive_counts),
                 positive_history_items_missing_metadata=len(positive_counts.keys() - metadata_ids),
                 catalog_items=len(catalog), sample_users=len(sample))
    splits = {name: _frame(rows, item_index) for name, rows in splits.items()}
    train_raw = _frame(train_rows, item_index)
    split_counts = pd.DataFrame([
        dict(split=name, stage=stage, **_counts(part))
        for name, frame in splits.items()
        for stage, part in [('before_catalog', frame), ('in_catalog', frame[frame.item_idx >= 0])]
    ])
    sample_stats = [dict(scope='full', users=stats['users'], items=stats['all_items'],
                         train_interactions=stats['train_interactions'], train_positive=stats['train_positive'],
                         test_interactions=stats['test_interactions'], test_positive=stats['test_positive'])]
    for scope, train, test in [('sample', train_raw, splits['test']),
                               ('sample_in_catalog', train_raw[train_raw.item_idx >= 0],
                                splits['test'][splits['test'].item_idx >= 0])]:
        sample_stats.append(dict(scope=scope, users=train.user_idx.nunique(),
                                 items=len(set(train.item_id) | set(test.item_id)),
                                 train_interactions=len(train), train_positive=int(train.label.sum()),
                                 test_interactions=len(test), test_positive=int(test.label.sum())))
    result = dict(**splits, train_raw=train_raw, catalog=catalog, users=users,
                  user_stats=pd.DataFrame(user_stats), global_stats=dict(stats),
                  split_counts=split_counts, sample_stats=pd.DataFrame(sample_stats), config=params)
    temporary = cache_path.with_suffix('.tmp')
    with gzip.open(temporary, 'wb', compresslevel=3) as stream:
        pickle.dump(dict(signature=signature, result=result), stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(cache_path)
    return result
