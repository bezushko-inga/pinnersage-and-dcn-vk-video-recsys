"""Шаблон решения Задачи 1 ДЗ 3: 4 базовых блока (PinnerSage + DCN / DCNv2).

Реализуйте 4 функции ниже, проверьте локально командой `python check_solution.py`
и отправьте этот файл (или .zip с ним) на AllCups.
"""

import torch
import torch.nn.functional as F


def pinnersage_medoid(embeddings: torch.Tensor) -> torch.Tensor:
    """Медоид кластера в PinnerSage: вектор с минимальной суммой L2-расстояний до остальных.

    Вход:
        embeddings: [N, D], N >= 1 (float32 / float64)
    Алгоритм:
        1. Посчитайте матрицу попарных евклидовых расстояний D_{ij} = ||x_i - x_j||_2.
        2. Найдите индекс i* = argmin_i sum_j D_{ij} (при равенстве — меньший индекс).
        3. Верните embeddings[i*] формы [D].
    """
    distances = torch.cdist(
        embeddings, embeddings, p=2, compute_mode="donot_use_mm_for_euclid_dist"
    )

    sums = distances.sum(dim=1)
    argmin = sums.argmin()

    return embeddings[argmin]


def pinnersage_cluster_importance(
    timestamps: torch.Tensor,
    cluster_ids: torch.Tensor,
    num_clusters: int,
    decay: float = 0.1,
) -> torch.Tensor:
    """Важность кластеров в PinnerSage по частоте и затуханию во времени.

    Входы:
        timestamps: [N] — временные метки событий (чем больше, тем свежее);
        cluster_ids: [N] (torch.long) — номер кластера каждого события в [0, num_clusters - 1];
        num_clusters: число кластеров C >= 1;
        decay: коэффициент экспоненциального затухания lambda >= 0.
    Формула:
        t_max = max_i timestamps[i]
        w_i = exp(-decay * (t_max - timestamps[i]))
        imp[c] = sum_{i: cluster_ids[i] == c} w_i
    Выход:
        importance: [num_clusters] (для пустых кластеров — 0.0).
    """
    t_max = timestamps.max()
    weights = torch.exp(-decay * (t_max - timestamps))

    importance = weights.new_zeros(num_clusters)
    importance.scatter_add_(0, cluster_ids, weights)

    return importance


def dcn_cross_layer(
    x0: torch.Tensor,
    xl: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Классический Cross Layer из DCN v1 (Wang et al., 2017).

    Входы:
        x0: [B, D] — исходный вектор признаков;
        xl: [B, D] — выход предыдущего cross-слоя;
        w: [D], bias: [D].
    Формула:
        x_{l+1} = x0 * (xl @ w).unsqueeze(-1) + bias + xl
    Выход:
        x_next: [B, D]
    """
    return x0 * (xl @ w).unsqueeze(-1) + bias + xl


def dcn_v2_cross_layer(
    x0: torch.Tensor,
    xl: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Low-rank Cross Layer из DCNv2 (Wang et al., 2021).

    Входы:
        x0: [B, D], xl: [B, D], u: [D, R], v: [R, D], bias: [D].
    Формула:
        x_{l+1} = x0 * ((xl @ v^T) @ u^T + bias) + xl
    Выход:
        x_next: [B, D]
    """
    return x0 * ((xl @ v.T) @ u.T + bias) + xl
