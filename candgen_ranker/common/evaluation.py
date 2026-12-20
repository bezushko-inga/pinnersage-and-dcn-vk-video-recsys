"""Метрики и валидация решений ДЗ 3.

* Multi-interest Recall@k: score(u, i) = max_k <u_k, v_i>, точный top-k с tie-break по item_id.
* Multi-objective graded NDCG@k: DCG = sum(gain / log2(pos + 1)), tie-break по item_id.
* GAUC (user-level ROC-AUC) для локальной диагностики голов multi-task ранкера.
"""
import io
import os
import zipfile
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np

MIN_INTERESTS = 2
MAX_INTERESTS = 8
MAX_DIM = 128
MAX_BYTES = 600 * 1024**2
USER_CHUNK = 8
FLOAT_TYPES = (np.dtype("float16"), np.dtype("float32"))
EXPECTED_ARRAYS = ["item_emb.npy", "user_emb.npy", "user_ids.npy"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def group_items(user: np.ndarray, item: np.ndarray) -> Dict[int, np.ndarray]:
    if len(user) == 0:
        return {}
    order = np.argsort(user, kind="stable")
    users, starts = np.unique(user[order], return_index=True)
    return {int(u): np.unique(a) for u, a in zip(users, np.split(item[order], starts[1:]))}


def validate_folds(user: np.ndarray, fold: np.ndarray) -> None:
    folds = set(fold.tolist())
    require(folds == {"public", "private"}, f"Expected public/private folds, got {sorted(folds)}")
    pub = set(user[fold == "public"].tolist())
    priv = set(user[fold == "private"].tolist())
    require(pub.isdisjoint(priv), "Public and private users must not overlap")


def _is_junk(name: str) -> bool:
    base = os.path.basename(name)
    return (
        name.endswith("/")
        or "__MACOSX/" in name
        or base.startswith("._")
        or base in (".DS_Store", "Thumbs.db")
    )


def _arrays_from_zip(archive: zipfile.ZipFile) -> Dict[str, np.ndarray]:
    entries = [f for f in archive.infolist() if not _is_junk(f.filename)]
    require(sum(f.file_size for f in entries) <= MAX_BYTES, "Expanded NPZ exceeds 600 MiB parser limit")
    inner = [f for f in entries if f.filename.endswith(".npz")]
    if len(inner) == 1 and len(entries) == 1:
        with archive.open(inner[0]) as raw:
            return _arrays_from_zip(zipfile.ZipFile(io.BytesIO(raw.read())))
    names = {os.path.basename(f.filename): f for f in entries}
    require(
        len(names) == len(entries) and sorted(names) == EXPECTED_ARRAYS,
        "NPZ must contain exactly user_ids, user_emb, item_emb",
    )
    arrays = {}
    for base, info in names.items():
        with archive.open(info) as raw:
            arrays[base[:-4]] = np.load(io.BytesIO(raw.read()), allow_pickle=False)
    return arrays


def _read_arrays(path: str) -> Dict[str, np.ndarray]:
    if os.path.isdir(path):
        files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(path)
            for f in fs
            if not _is_junk(os.path.join(r, f))
        )
        require(sum(os.path.getsize(f) for f in files) <= MAX_BYTES, "Submission exceeds 600 MiB parser limit")
        if len(files) == 1 and zipfile.is_zipfile(files[0]):
            return _read_arrays(files[0])
        names = {os.path.basename(f): f for f in files}
        require(
            len(names) == len(files) and sorted(names) == EXPECTED_ARRAYS,
            "NPZ must contain exactly user_ids, user_emb, item_emb",
        )
        return {b[:-4]: np.load(f, allow_pickle=False) for b, f in names.items()}
    require(os.path.getsize(path) <= MAX_BYTES, "Submission exceeds 600 MiB parser limit")
    require(
        zipfile.is_zipfile(path),
        "Submission must be a .npz saved with np.savez (user_ids, user_emb, item_emb)",
    )
    with zipfile.ZipFile(path) as archive:
        return _arrays_from_zip(archive)


def load_multi_interest_embeddings(
    path: str,
    expected_users: np.ndarray,
    n_items: int = 500_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Читает и проверяет .npz для multi-interest кандидатогенерации.

    Ожидаемые формы:
      * user_ids: [U] целые числа (точное множество expected_users);
      * user_emb: [U, K, d] float16/float32, 2 <= K <= 8, 1 <= d <= 128;
      * item_emb: [n_items, d] float16/float32.
    """
    z = _read_arrays(path)
    users, user_emb, item_emb = z["user_ids"], z["user_emb"], z["item_emb"]
    require(users.dtype.kind in "iu", "user_ids must be integers")
    require(
        users.shape == (len(expected_users),),
        f"user_ids must list all {len(expected_users)} test users, got shape {users.shape}",
    )
    require(
        item_emb.ndim == 2 and item_emb.shape[0] == n_items and 1 <= item_emb.shape[1] <= MAX_DIM,
        f"item_emb must have shape [{n_items}, d] with 1 <= d <= {MAX_DIM}, got {item_emb.shape}",
    )
    dim = item_emb.shape[1]
    require(
        user_emb.ndim == 3
        and user_emb.shape[0] == len(expected_users)
        and MIN_INTERESTS <= user_emb.shape[1] <= MAX_INTERESTS
        and user_emb.shape[2] == dim,
        f"user_emb must have shape [U, K, d] with {MIN_INTERESTS} <= K <= {MAX_INTERESTS} and d={dim}, got {user_emb.shape}",
    )
    require(
        user_emb.dtype in FLOAT_TYPES and item_emb.dtype in FLOAT_TYPES,
        "Embeddings must be float16 or float32",
    )
    users = users.astype(np.int64)
    user_emb = user_emb.astype(np.float32)
    item_emb = item_emb.astype(np.float32)
    require(
        np.array_equal(np.sort(users), np.sort(expected_users)),
        "User IDs must equal expected set exactly, without duplicates or extras",
    )
    require(
        np.isfinite(user_emb).all() and np.isfinite(item_emb).all(),
        "Embeddings contain NaN/Inf",
    )
    return users, user_emb, item_emb


def exact_topk(scores: np.ndarray, seen: Iterable[int] = (), k: int = 100) -> np.ndarray:
    """Точный top-k по убыванию scores; при равенстве выше меньший item_id."""
    require(scores.ndim == 1 and np.isfinite(scores).all(), "Non-finite dot products")
    scores = scores.copy()
    seen_arr = np.asarray(seen, dtype=np.int64)
    if len(seen_arr):
        require(((seen_arr >= 0) & (seen_arr < len(scores))).all(), "Seen ID outside catalog")
        scores[seen_arr] = -np.inf
    available = int(np.isfinite(scores).sum())
    take = min(k, available)
    if take == 0:
        return np.empty(0, dtype=np.int64)
    n = len(scores)
    thr = float(np.partition(scores, n - take)[n - take])
    strict = np.flatnonzero(scores > thr)
    if len(strict) > 1:
        strict = strict[np.lexsort((strict, -scores[strict]))]
    need_ties = take - len(strict)
    if need_ties > 0:
        # flatnonzero возвращает индексы по возрастанию -> tie-break по меньшему item_id автоматический
        ties = np.flatnonzero(scores == thr)[:need_ties]
        return np.concatenate([strict, ties]).astype(np.int64, copy=False)
    return strict[:take].astype(np.int64, copy=False)


def multi_interest_recall_at_k(
    users: np.ndarray,
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    targets: Mapping[int, np.ndarray],
    seen: Mapping[int, np.ndarray],
    k: int = 100,
) -> float:
    """Точный Recall@k для multi-interest модели: s(u, i) = max_m <u_m, v_i>."""
    require(len(targets) > 0, "No target users to evaluate")
    pos_by_user = {int(u): idx for idx, u in enumerate(users)}
    eval_users = sorted(targets)
    eval_rows = np.array([pos_by_user[u] for u in eval_users], dtype=np.int64)
    item_t = np.ascontiguousarray(item_emb.T)  # [d, N]
    k_int = user_emb.shape[1]
    recalls = []
    for start in range(0, len(eval_users), USER_CHUNK):
        chunk_users = eval_users[start : start + USER_CHUNK]
        chunk_emb = user_emb[eval_rows[start : start + USER_CHUNK]]  # [C, K, d]
        flat_scores = chunk_emb.reshape(-1, chunk_emb.shape[-1]) @ item_t  # [C*K, N]
        max_scores = flat_scores.reshape(len(chunk_users), k_int, -1).max(axis=1)  # [C, N]
        for u, scores in zip(chunk_users, max_scores):
            gold = targets[u]
            if len(gold) == 0:
                continue
            top = exact_topk(scores, seen.get(u, ()), k=k)
            hits = int(np.isin(top, gold, assume_unique=True).sum())
            recalls.append(hits / min(len(gold), k))
    require(len(recalls) > 0, "No users with non-empty targets")
    return float(np.mean(recalls))


def interest_diversity_stats(user_emb: np.ndarray) -> Dict[str, float]:
    """Диагностика коллапса интересов (Лекция 6, слайд 20).

    Возвращает средний попарный косинус между интересами одного пользователя
    и долю пар интересов с косинусом > 0.95.
    """
    require(user_emb.ndim == 3 and user_emb.shape[1] >= 2, "Expected user_emb [U, K, d] with K >= 2")
    u = user_emb.astype(np.float32, copy=False)
    norms = np.linalg.norm(u, axis=-1, keepdims=True)
    u_norm = u / np.maximum(norms, 1e-12)
    sim = np.matmul(u_norm, np.swapaxes(u_norm, -1, -2))  # [U, K, K]
    k = u.shape[1]
    tri = np.triu_indices(k, k=1)
    pairs = sim[:, tri[0], tri[1]]
    return {
        "mean_pairwise_cos": float(np.mean(pairs)),
        "collapse_rate_095": float(np.mean(pairs > 0.95)),
    }


def align_scores(
    gold_u: np.ndarray,
    gold_i: np.ndarray,
    sub_u: np.ndarray,
    sub_i: np.ndarray,
    sub_s: np.ndarray,
) -> np.ndarray:
    """Выравнивает скоры посылки в порядок эталонных пар (user_id, item_id)."""
    require(len(sub_u) == len(gold_u), f"Expected {len(gold_u)} rows, got {len(sub_u)}")
    require(np.isfinite(sub_s).all(), "Scores must be finite numbers")
    key_shift = int(max(gold_i.max(), sub_i.max())) + 1
    gold_key = gold_u.astype(np.int64) * key_shift + gold_i.astype(np.int64)
    sub_key = sub_u.astype(np.int64) * key_shift + sub_i.astype(np.int64)
    sub_order = np.argsort(sub_key, kind="stable")
    sub_sorted = sub_key[sub_order]
    require(np.all(sub_sorted[1:] != sub_sorted[:-1]), "Duplicate (user_id, item_id) pairs in submission")
    gold_order = np.argsort(gold_key, kind="stable")
    require(
        np.array_equal(gold_key[gold_order], sub_sorted),
        "Submission (user_id, item_id) pairs do not match test set",
    )
    aligned = np.empty_like(sub_s, dtype=np.float64)
    aligned[gold_order] = sub_s[sub_order]
    return aligned


def ndcg_by_user(
    user: np.ndarray,
    item: np.ndarray,
    gain: np.ndarray,
    score: np.ndarray,
    k: int = 10,
) -> float:
    """Средний graded NDCG@k по пользователям с sum(gain) > 0; ничьи по меньшему item_id."""
    require(len(user) == len(item) == len(gain) == len(score), "Mismatched array lengths")
    require(np.isfinite(score).all(), "Scores must be finite")
    gain = np.asarray(gain, dtype=np.float64)
    require(np.all(gain >= 0.0) and np.isfinite(gain).all(), "Gains must be finite and non-negative")
    order = np.argsort(user, kind="stable")
    users, starts = np.unique(user[order], return_index=True)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs = []
    for idx in np.split(order, starts[1:]):
        g = gain[idx]
        if g.sum() <= 0.0:
            continue
        it = item[idx]
        sc = score[idx]
        take = min(k, len(idx))
        pred_ord = np.lexsort((it, -sc))[:take]
        ideal_g = np.sort(g)[::-1][:take]
        dcg = float(np.dot(g[pred_ord], discounts[:take]))
        idcg = float(np.dot(ideal_g, discounts[:take]))
        if idcg > 0.0:
            ndcgs.append(dcg / idcg)
    require(len(ndcgs) > 0, "No users with positive gain")
    return float(np.mean(ndcgs))


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    pos_sorted = pos[order]
    # средние ранги для ничьих (1-based)
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos_sorted].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def gauc_by_user(
    user: np.ndarray,
    label: np.ndarray,
    score: np.ndarray,
) -> Tuple[float, int]:
    """Средний user-level ROC-AUC (GAUC) по пользователям с обоими классами.

    Возвращает (gauc, n_users_included).
    """
    require(len(user) == len(label) == len(score), "Mismatched array lengths")
    order = np.argsort(user, kind="stable")
    _, starts = np.unique(user[order], return_index=True)
    aucs = []
    for idx in np.split(order, starts[1:]):
        auc = _roc_auc_exact(label[idx], score[idx])
        if np.isfinite(auc):
            aucs.append(auc)
    require(len(aucs) > 0, "No users with both positive and negative labels")
    return float(np.mean(aucs)), len(aucs)
