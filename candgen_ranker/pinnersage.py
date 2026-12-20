"""Кандидатогенерация PinnerSage на CPU (Лекция 6, слайд 18).

Алгоритм:
1. Берём последние позитивные просмотры пользователя и их контентные эмбеддинги.
2. Запускаем иерархическую кластеризацию Ward (`ward_cluster`).
3. Считаем важность каждого кластера через `blocks.pinnersage_cluster_importance`.
4. Отбираем top-K самых важных кластеров и представляем каждый его медоидом (`blocks.pinnersage_medoid`).
"""

from typing import Optional

import numpy as np
import torch

import blocks


def ward_cluster(embeddings: np.ndarray, num_clusters: int) -> np.ndarray:
    """Агломеративная иерархическая кластеризация по критерию Уорда (чистый NumPy).

    Входы:
        embeddings: [N, D] (float32 / float64), N >= 1;
        num_clusters: целевое число кластеров C >= 1.
    Выход:
        labels: [N] (int64) — номера кластеров в [0, min(N, C) - 1].
    """
    x = np.asarray(embeddings, dtype=np.float64)
    n = len(x)
    k_target = max(1, min(n, int(num_clusters)))
    if k_target == n:
        return np.arange(n, dtype=np.int64)
    if k_target == 1:
        return np.zeros(n, dtype=np.int64)

    centroids = x.copy()
    sizes = np.ones(n, dtype=np.float64)
    members = [[i] for i in range(n)]
    active = np.ones(n, dtype=bool)

    # Попарная матрица прироста дисперсии Ward: (n_i * n_j / (n_i + n_j)) * ||c_i - c_j||^2
    sq_norms = np.sum(centroids * centroids, axis=1)
    sq_dists = np.maximum(
        0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (centroids @ centroids.T)
    )
    cost = 0.5 * sq_dists
    np.fill_diagonal(cost, np.inf)

    n_active = n
    while n_active > k_target:
        flat_idx = int(np.argmin(cost))
        a, b = divmod(flat_idx, n)
        if a > b:
            a, b = b, a

        # Сливаем b -> a
        na, nb = sizes[a], sizes[b]
        n_new = na + nb
        centroids[a] = (na * centroids[a] + nb * centroids[b]) / n_new
        sizes[a] = n_new
        members[a].extend(members[b])
        members[b] = []
        active[b] = False
        n_active -= 1

        cost[b, :] = np.inf
        cost[:, b] = np.inf

        # Пересчитываем Ward-расстояние от нового кластера a до всех активных кластеров
        act_idx = np.flatnonzero(active)
        act_idx = act_idx[act_idx != a]
        if len(act_idx):
            diff = centroids[act_idx] - centroids[a]
            d2 = np.sum(diff * diff, axis=1)
            new_costs = (sizes[act_idx] * n_new / (sizes[act_idx] + n_new)) * d2
            cost[a, act_idx] = new_costs
            cost[act_idx, a] = new_costs
        cost[a, a] = np.inf

    labels = np.empty(n, dtype=np.int64)
    for cid, idx in enumerate(np.flatnonzero(active)):
        labels[members[idx]] = cid
    return labels


def build_mean_user_embeddings(
    user_ids: np.ndarray,
    hist,
    item_emb_norm: np.ndarray,
    max_history: int = 100,
) -> np.ndarray:
    """Одновекторный бейзлайн (K = 1): L2-нормированное среднее эмбеддингов истории."""
    dim = item_emb_norm.shape[1]
    fallback = item_emb_norm.mean(axis=0)
    fallback /= max(float(np.linalg.norm(fallback)), 1e-12)
    out = np.empty((len(user_ids), 1, dim), dtype=np.float32)
    for idx, uid in enumerate(user_ids):
        items = hist.before(int(uid), max_len=max_history)
        if len(items) == 0:
            out[idx, 0] = fallback
            continue
        vec = item_emb_norm[items].mean(axis=0)
        norm = float(np.linalg.norm(vec))
        out[idx, 0] = vec / norm if norm > 1e-12 else fallback
    return out


def build_pinnersage_user_embeddings(
    user_ids: np.ndarray,
    hist,
    item_emb_norm: np.ndarray,
    num_interests: int = 4,
    num_clusters: Optional[int] = None,
    max_history: int = 100,
    decay: float = 0.1,
    time_scale: float = 1.0,
) -> np.ndarray:
    """Строит K векторов интересов PinnerSage на каждого пользователя.

    TODO: реализуйте цикл по user_ids:
      1. Получите последние `max_history` позитивов пользователя через `hist.before_with_ts(uid, max_len=max_history)`.
      2. Если история пуста — заполните все K слотов fallback-вектором (средний эмбеддинг каталога).
      3. Кластеризуйте эмбеддинги истории через `ward_cluster(emb, c_target)`, где
         число кластеров ограничено длиной истории. По умолчанию берите по одному кластеру на четыре события, от K до 2K.
      4. Посчитайте важность кластеров через `blocks.pinnersage_cluster_importance(...)`
         (номер недели хранится в старших 32 битах `ts`; возраст в днях разделите на `time_scale`) и выберите top-K кластеров.
      5. Для каждого выбранного кластера вычислите медоид через `blocks.pinnersage_medoid(...)`.
         Если кластеров меньше K, дополните оставшиеся слоты наиболее важными медоидами.
    """
    dim = item_emb_norm.shape[1]

    fallback = item_emb_norm.mean(axis=0)
    fallback /= max(float(np.linalg.norm(fallback)), 1e-12)

    out = np.empty((len(user_ids), num_interests, dim), dtype=np.float32)

    for i, uid in enumerate(user_ids):
        items, ts = hist.before_with_ts(int(uid), max_len=max_history)

        if len(items) == 0:
            out[i] = fallback
        else:
            embedding = item_emb_norm[items]

            n = len(items)

            if num_clusters is None:
                c_target = min(n, max(num_interests, min(2 * num_interests, n // 4)))
            else:
                c_target = min(n, max(1, num_clusters))

            labels = ward_cluster(embedding, c_target)

            weeks = ts >> 32
            timestamps = torch.as_tensor(weeks * 7.0 / time_scale, dtype=torch.float64)

            cluster_ids = torch.as_tensor(labels, dtype=torch.long)
            importance = blocks.pinnersage_cluster_importance(
                timestamps, cluster_ids, c_target, decay
            )

            top_clusters = torch.argsort(importance, descending=True, stable=True)[
                :num_interests
            ]

            medoids = []

            for cid in top_clusters.tolist():
                cluster_emb = torch.from_numpy(embedding[labels == cid])
                medoid = blocks.pinnersage_medoid(cluster_emb)
                medoids.append(medoid.numpy())

            for k in range(num_interests):
                out[i, k] = medoids[k % len(medoids)]

    return out
