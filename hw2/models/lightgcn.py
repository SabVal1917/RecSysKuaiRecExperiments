"""LightGCN with BPR: https://arxiv.org/abs/2002.02126."""

import numpy as np
import torch
from scipy import sparse


class LightGCN:
    def __init__(self, n_factors=32, n_layers=2, n_epochs=30, lr=0.03,
                 reg=1e-4, batch_size=65536, seed=42, n_threads=1):
        self.n_factors = n_factors
        self.n_layers = n_layers
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.batch_size = batch_size
        self.seed = seed
        self.n_threads = n_threads

    def fit(self, history, negatives=None):
        """Обучает эмбеддинги только по известной истории."""
        if min(self.n_factors, self.batch_size, self.n_threads, self.n_epochs) < 1:
            raise ValueError('Training sizes must be positive')
        if self.n_layers < 0 or self.lr <= 0 or self.reg < 0:
            raise ValueError('Invalid training parameters')
        history = sparse.csr_matrix(history, dtype=np.float32, copy=True)
        history.sum_duplicates()
        history.eliminate_zeros()
        history.sort_indices()
        history.data.fill(1.0)
        n_users, n_items = history.shape
        if not history.nnz:
            raise ValueError('Positive history is empty')
        negative_matrix = None
        if negatives is not None:
            negative_matrix = sparse.csr_matrix(negatives, dtype=np.float32, copy=True)
            if negative_matrix.shape != history.shape:
                raise ValueError('History and negative shapes must match')
            negative_matrix.sum_duplicates()
            negative_matrix.eliminate_zeros()
            negative_matrix.data.fill(1.0)
            negative_matrix -= negative_matrix.multiply(history)
            negative_matrix.eliminate_zeros()
            negative_matrix.sort_indices()
        graph_users, graph_items = history.nonzero()
        keep = (np.diff(history.indptr) < n_items)[graph_users]
        users, items = graph_users[keep], graph_items[keep]
        if not len(users):
            raise ValueError('No unseen items for active users')
        active, starts = np.unique(users, return_index=True)
        ends = np.r_[starts[1:], len(users)]
        groups = []
        for user, start, end in zip(active, starts, ends):
            seen = history.indices[history.indptr[user]:history.indptr[user + 1]]
            pool = np.empty(0, dtype=np.int64)
            if negative_matrix is not None:
                pool = negative_matrix.indices[negative_matrix.indptr[user]:negative_matrix.indptr[user + 1]]
            if not pool.size and len(seen) > n_items // 2:
                pool = np.setdiff1d(np.arange(n_items), seen, assume_unique=True)
            groups.append((start, end, seen, pool))
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.n_threads)

        def sample_negatives():
            sampled = np.empty(len(users), dtype=np.int64)
            for start, end, seen, pool in groups:
                if pool.size:
                    sampled[start:end] = rng.choice(pool, size=end - start)
                    continue
                values = rng.integers(n_items, size=end - start)
                for _ in range(10):
                    bad = np.isin(values, seen)
                    if not bad.any():
                        break
                    values[bad] = rng.integers(n_items, size=int(bad.sum()))
                bad = np.isin(values, seen)
                if bad.any():
                    unseen = np.setdiff1d(np.arange(n_items), seen, assume_unique=True)
                    values[bad] = rng.choice(unseen, size=int(bad.sum()))
                sampled[start:end] = values
            return sampled

        rows = np.r_[graph_users, graph_items + n_users]
        cols = np.r_[graph_items + n_users, graph_users]
        degree = np.bincount(rows, minlength=n_users + n_items).astype(np.float32)
        weights = 1.0 / np.sqrt(degree[rows] * degree[cols])
        adjacency = torch.sparse_coo_tensor(
            torch.from_numpy(np.stack([rows, cols]).astype(np.int64)),
            torch.from_numpy(weights), size=(n_users + n_items, n_users + n_items),
            check_invariants=True,
        ).coalesce()
        embeddings = torch.nn.Parameter(torch.empty(n_users + n_items, self.n_factors).normal_(std=0.1))
        optimizer = torch.optim.Adam([embeddings], lr=self.lr)

        def propagate():
            current, total = embeddings, embeddings
            for _ in range(self.n_layers):
                current = torch.sparse.mm(adjacency, current)
                total = total + current
            return total / (self.n_layers + 1)

        self.history_ = []
        for epoch in range(self.n_epochs):
            negative_items = sample_negatives()
            order = rng.permutation(len(users))
            epoch_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                selection = order[start:start + self.batch_size]
                user = torch.from_numpy(users[selection].astype(np.int64))
                positive = torch.from_numpy(items[selection].astype(np.int64) + n_users)
                negative = torch.from_numpy(negative_items[selection] + n_users)
                optimizer.zero_grad(set_to_none=True)
                final = propagate()
                margin = (final[user] * (final[positive] - final[negative])).sum(dim=1)
                penalty = (embeddings[user].square().sum() + embeddings[positive].square().sum()
                           + embeddings[negative].square().sum()) / (2 * len(selection))
                loss = torch.nn.functional.softplus(-margin).mean() + self.reg * penalty
                if not torch.isfinite(loss):
                    raise FloatingPointError('LightGCN loss is not finite')
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(selection)
            self.history_.append(dict(epoch=epoch + 1, loss=epoch_loss / len(users)))
        with torch.no_grad():
            factors = propagate().numpy()
        self.user_factors_, self.item_factors_ = factors[:n_users].copy(), factors[n_users:].copy()
        return self
