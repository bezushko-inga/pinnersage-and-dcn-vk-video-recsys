"""Данные для ДЗ 3 (PinnerSage кандидатогенерация и DCN / DCNv2 ранжирование).

Читает публичную часть VK-LSVD 500k (ту же, что в ДЗ 2), строит истории пользователей
и датасет ранкера. Этот файл менять не нужно.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from common.labels import positive_expr

MAX_HISTORY = 50
CONTEXT_COLS = ("place", "platform", "agent")


def _ensure_context_cols(df: pl.DataFrame) -> pl.DataFrame:
    missing = [
        pl.lit(0, dtype=pl.Int64).alias(c) for c in CONTEXT_COLS if c not in df.columns
    ]
    return df.with_columns(missing) if missing else df


class VkLsvd:
    """Всё, что лежит в public/ датасета vk_lsvd_500k, в удобном виде."""

    def __init__(self, data_dir: str):
        p = lambda name: os.path.join(data_dir, "public", name)
        self.items = pl.read_parquet(p("items.parquet")).sort("item_id")
        self.users = pl.read_parquet(p("users.parquet")).sort("user_id")
        self.content = np.load(p("item_embeddings.npy"), allow_pickle=False).astype(
            np.float32
        )
        norms = np.linalg.norm(self.content, axis=-1, keepdims=True)
        self.content_norm = self.content / np.maximum(norms, 1e-12)

        raw_train = _ensure_context_cols(pl.read_parquet(p("train.parquet")))
        self.events = (
            raw_train.join(self.items.select("item_id", "duration"), on="item_id")
            .with_columns(positive_expr().alias("label"))
            .sort("ts")
        )
        self.candgen_test_users = pl.read_parquet(p("candgen_test_users.parquet"))[
            "user_id"
        ].to_numpy()
        self.ranker_test_pairs = _ensure_context_cols(
            pl.read_parquet(p("ranker_test_pairs.parquet"))
        )
        self.n_items = self.items.height
        self.n_users = int(self.users["user_id"].max()) + 1

        # Признаки айтемов и пользователей (индекс = id)
        self.item_author = torch.from_numpy(
            self.items["author_id"].to_numpy().astype(np.int64)
        )
        self.item_duration = torch.from_numpy(
            self.items["duration"].to_numpy().astype(np.float32)
        )
        if "popularity_rank" in self.items.columns:
            pop_rank = self.items["popularity_rank"].to_numpy().astype(np.float32)
        else:
            pop_rank = np.arange(self.n_items, dtype=np.float32)
        self.item_pop_rank = torch.from_numpy(pop_rank)

        users = (
            pl.DataFrame({"user_id": np.arange(self.n_users, dtype=np.uint32)})
            .join(self.users, on="user_id", how="left")
            .fill_null(0)
        )
        self.user_age = torch.from_numpy(users["age"].to_numpy().astype(np.int64))
        self.user_gender = torch.from_numpy(users["gender"].to_numpy().astype(np.int64))
        self.user_geo = torch.from_numpy(users["geo"].to_numpy().astype(np.int64))

        self.context_cardinalities = {
            c: max(
                int(self.events[c].max() or 0),
                int(self.ranker_test_pairs[c].max() or 0),
            )
            + 2
            for c in CONTEXT_COLS
        }

    def split(self, val_week: Optional[int] = 24):
        """Локальная валидация: всё до val_week — обучение, val_week — проверка."""
        if val_week is None:
            return self.events, None
        return self.events.filter(pl.col("week") < val_week), self.events.filter(
            pl.col("week") == val_week
        )


class Histories:
    """Позитивы каждого пользователя (item_id и ts) в порядке времени."""

    def __init__(self, events: pl.DataFrame):
        pos = (
            events.filter(pl.col("label")).select("user_id", "item_id", "ts").sort("ts")
        )
        g = pos.group_by("user_id", maintain_order=True).agg("item_id", "ts")
        self.items: Dict[int, np.ndarray] = {}
        self.ts: Dict[int, np.ndarray] = {}
        for u, it, ts in zip(
            g["user_id"].to_list(), g["item_id"].to_list(), g["ts"].to_list()
        ):
            self.items[int(u)] = np.asarray(it, dtype=np.int64)
            self.ts[int(u)] = np.asarray(ts, dtype=np.int64)

    def before(
        self, user: int, ts: Optional[int] = None, max_len: int = MAX_HISTORY
    ) -> np.ndarray:
        """Последние max_len позитивов пользователя строго до момента ts (ts=None — вся история)."""
        items, _ = self.before_with_ts(user, ts=ts, max_len=max_len)
        return items

    def before_with_ts(
        self, user: int, ts: Optional[int] = None, max_len: int = MAX_HISTORY
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Последние max_len позитивов (items, timestamps) строго до момента ts."""
        items = self.items.get(int(user))
        if items is None:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        timestamps = self.ts[int(user)]
        end = (
            len(items)
            if ts is None
            else int(np.searchsorted(timestamps, ts, side="left"))
        )
        start = max(0, end - max_len)
        return items[start:end], timestamps[start:end]


class RankerDataset(Dataset):
    """Ранкер: показы обучающих недель с бинарной меткой label и контекстом.

    При повторных показах пары (user, item) внутри недели label берётся через .any(),
    а контекст (place, platform, agent) и ts — по первому показу (.first()) после сортировки по ts,
    что совпадает со сборкой скрытого теста (build_vklsvd_500k.py).
    """

    def __init__(
        self,
        hist: Histories,
        events: pl.DataFrame,
        weeks: List[int],
        max_per_user: int = 100,
        seed: int = 0,
    ):
        self.hist = hist
        shows = (
            events.filter(pl.col("week").is_in(weeks))
            .sort("ts")
            .group_by("user_id", "item_id", "week", maintain_order=True)
            .agg(
                pl.col("label").any(),
                pl.col("ts").first(),
                pl.col("place").first(),
                pl.col("platform").first(),
                pl.col("agent").first(),
            )
            .sort("user_id", "ts")
            .filter(
                pl.int_range(pl.len()).shuffle(seed=seed).over("user_id") < max_per_user
            )
        )
        self.users = shows["user_id"].to_numpy().astype(np.int64)
        self.items = shows["item_id"].to_numpy().astype(np.int64)
        self.ts = shows["ts"].to_numpy().astype(np.int64)
        self.place = shows["place"].to_numpy().astype(np.int64)
        self.platform = shows["platform"].to_numpy().astype(np.int64)
        self.agent = shows["agent"].to_numpy().astype(np.int64)
        self.label = shows["label"].to_numpy().astype(np.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, i):
        u = int(self.users[i])
        return {
            "user_id": u,
            "history": self.hist.before(u, int(self.ts[i])),
            "item_id": int(self.items[i]),
            "place": int(self.place[i]),
            "platform": int(self.platform[i]),
            "agent": int(self.agent[i]),
            "label": float(self.label[i]),
        }


def collate(batch: List[dict]) -> Dict[str, torch.Tensor]:
    """Паддинг историй до общей длины: history [B, L] (0 там, где mask=False), mask [B, L]."""
    max_len = max(1, max(len(b["history"]) for b in batch))
    history = torch.zeros(len(batch), max_len, dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for k, b in enumerate(batch):
        n = len(b["history"])
        if n:
            history[k, :n] = torch.from_numpy(np.asarray(b["history"], dtype=np.int64))
            mask[k, :n] = True
    out: Dict[str, torch.Tensor] = {
        "user_id": torch.tensor([b["user_id"] for b in batch], dtype=torch.long),
        "history": history,
        "mask": mask,
        "item_id": torch.tensor([b["item_id"] for b in batch], dtype=torch.long),
        "place": torch.tensor([b["place"] for b in batch], dtype=torch.long),
        "platform": torch.tensor([b["platform"] for b in batch], dtype=torch.long),
        "agent": torch.tensor([b["agent"] for b in batch], dtype=torch.long),
    }
    if "label" in batch[0]:
        out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    return out
