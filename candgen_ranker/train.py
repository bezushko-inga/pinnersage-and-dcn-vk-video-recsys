"""Обучение, локальная валидация и сборка сабмитов ДЗ 3 (PinnerSage + DCN / DCNv2).

Примеры запуска:
    python train.py --data ./vk_lsvd_500k --task pinnersage --mode local
    python train.py --data ./vk_lsvd_500k --task pinnersage --mode final
    python train.py --data ./vk_lsvd_500k --task dcn --mode local
    python train.py --data ./vk_lsvd_500k --task dcn --mode final
"""

import argparse
import os
import random
from typing import Dict

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import Histories, MAX_HISTORY, RankerDataset, VkLsvd, collate
from common.evaluation import (
    gauc_by_user,
    group_items,
    interest_diversity_stats,
    multi_interest_recall_at_k,
    ndcg_by_user,
)
from model import DCNRanker
from pinnersage import build_mean_user_embeddings, build_pinnersage_user_embeddings


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def item_feature_dict(data: VkLsvd) -> Dict[str, torch.Tensor]:
    return {
        "content": torch.from_numpy(data.content),
        "author": data.item_author,
        "duration": data.item_duration,
        "pop_rank": data.item_pop_rank,
    }


def user_feature_dict(data: VkLsvd) -> Dict[str, torch.Tensor]:
    return {"age": data.user_age, "gender": data.user_gender, "geo": data.user_geo}


def local_candgen_items(tr: pl.DataFrame, va: pl.DataFrame):
    """История показов и новые позитивы следующей недели у пользователей с историей."""
    seen = group_items(tr["user_id"].to_numpy(), tr["item_id"].to_numpy())
    positives = va.filter(pl.col("label"))
    gold = group_items(positives["user_id"].to_numpy(), positives["item_id"].to_numpy())
    targets = {}
    for uid in gold.keys() & seen.keys():
        unseen = np.setdiff1d(gold[uid], seen[uid], assume_unique=True)
        if unseen.size:
            targets[uid] = unseen
    return seen, targets


def build_local_ranker_val_pairs(va: pl.DataFrame) -> pl.DataFrame:
    """Агрегирует локальную неделю валидации по правилам скрытого теста (build_vklsvd_500k.py).

    1. Сортирует события по ts и группирует по (user_id, item_id):
       label = any(label), контекст (place, platform, agent) — по первому показу (.first()).
    2. Оставляет пользователей с не менее чем 10 парами и одновременно позитивами и негативами
       (n >= 10, 0 < n_pos < n).
    """
    pairs = (
        va.sort("ts")
        .group_by("user_id", "item_id", maintain_order=True)
        .agg(
            pl.col("label").any(),
            pl.col("place").first(),
            pl.col("platform").first(),
            pl.col("agent").first(),
        )
    )
    valid_users = (
        pairs.group_by("user_id")
        .agg(pl.len().alias("n"), pl.col("label").sum().alias("n_pos"))
        .filter(
            (pl.col("n") >= 10)
            & (pl.col("n_pos") > 0)
            & (pl.col("n_pos") < pl.col("n"))
        )
        .select("user_id")
    )
    return pairs.join(valid_users, on="user_id", how="semi").sort("user_id", "item_id")


@torch.no_grad()
def predict_ranker_pairs(
    model: DCNRanker,
    hist: Histories,
    pairs: pl.DataFrame,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    users = pairs["user_id"].to_numpy().astype(np.int64)
    items = pairs["item_id"].to_numpy().astype(np.int64)
    place = pairs["place"].to_numpy().astype(np.int64)
    platform = pairs["platform"].to_numpy().astype(np.int64)
    agent = pairs["agent"].to_numpy().astype(np.int64)
    scores = np.empty(len(users), dtype=np.float64)

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        rows = [
            {
                "user_id": int(users[i]),
                "history": hist.before(int(users[i]), max_len=MAX_HISTORY),
                "item_id": int(items[i]),
                "place": int(place[i]),
                "platform": int(platform[i]),
                "agent": int(agent[i]),
            }
            for i in range(start, end)
        ]
        batch = {k: v.to(device) for k, v in collate(rows).items()}
        scores[start:end] = model(batch).cpu().numpy()
    return scores


def run_pinnersage(data: VkLsvd, args) -> None:
    tr, va = data.split(24 if args.mode == "local" else None)
    hist = Histories(tr)
    item_emb = data.content_norm.astype(np.float32)

    if args.mode == "local":
        seen, targets = local_candgen_items(tr, va)
        val_users = np.array(sorted(targets), dtype=np.int64)

        base_emb = build_mean_user_embeddings(
            val_users, hist, item_emb, max_history=args.max_history
        )
        base_rec = multi_interest_recall_at_k(
            val_users, base_emb, item_emb, targets, seen, k=100
        )
        print(
            f"LOCAL baseline (K=1 mean) Recall@100: {base_rec:.6f} ({base_rec * 100:.2f} pts)"
        )

        ps_emb = build_pinnersage_user_embeddings(
            val_users,
            hist,
            item_emb,
            num_interests=args.num_interests,
            num_clusters=args.num_clusters,
            max_history=args.max_history,
            decay=args.decay,
            time_scale=args.time_scale,
        )
        ps_rec = multi_interest_recall_at_k(
            val_users, ps_emb, item_emb, targets, seen, k=100
        )
        div = interest_diversity_stats(ps_emb)
        print(
            f"LOCAL pinnersage (K={args.num_interests}) Recall@100: {ps_rec:.6f} ({ps_rec * 100:.2f} pts) | "
            f"mean_pairwise_cos={div['mean_pairwise_cos']:.4f}, collapse_rate_095={div['collapse_rate_095']:.4f}"
        )
        return

    test_users = data.candgen_test_users.astype(np.int64)
    user_emb = build_pinnersage_user_embeddings(
        test_users,
        hist,
        item_emb,
        num_interests=args.num_interests,
        num_clusters=args.num_clusters,
        max_history=args.max_history,
        decay=args.decay,
        time_scale=args.time_scale,
    )
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "pinnersage_submission.npz")
    np.savez(
        out_path,
        user_ids=test_users.astype(np.int64),
        user_emb=user_emb.astype(np.float16),
        item_emb=item_emb.astype(np.float16),
    )
    print(f"Saved {out_path} (user_emb={user_emb.shape}, item_emb={item_emb.shape})")


def train_dcn_model(
    data: VkLsvd,
    tr: pl.DataFrame,
    hist: Histories,
    args,
    device: torch.device,
) -> DCNRanker:
    avail_weeks = sorted(tr["week"].unique().to_list())
    train_weeks = avail_weeks[-args.ranker_weeks :]
    ds = RankerDataset(
        hist, tr, train_weeks, max_per_user=args.max_per_user, seed=args.seed
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )

    model = DCNRanker(
        dim=args.dim,
        item_features=item_feature_dict(data),
        user_features=user_feature_dict(data),
        context_cardinalities=data.context_cardinalities,
        arch=args.arch,
        cross_layers=args.cross_layers,
        cross_rank=args.cross_rank,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_steps = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        print(
            f"[{args.arch}] epoch {epoch}/{args.epochs} loss={total_loss / max(1, n_steps):.4f}"
        )
    return model


def run_dcn(data: VkLsvd, args, device: torch.device) -> None:
    tr, va = data.split(24 if args.mode == "local" else None)
    hist = Histories(tr)
    model = train_dcn_model(data, tr, hist, args, device)

    if args.mode == "local":
        val_pairs = build_local_ranker_val_pairs(va)
        scores = predict_ranker_pairs(
            model, hist, val_pairs, device, batch_size=args.batch_size * 2
        )
        u = val_pairs["user_id"].to_numpy().astype(np.int64)
        it = val_pairs["item_id"].to_numpy().astype(np.int64)
        y = val_pairs["label"].to_numpy().astype(np.float64)
        ndcg = ndcg_by_user(u, it, y, scores, k=10)
        gauc, _ = gauc_by_user(u, y, scores)
        print(
            f"LOCAL {args.arch} NDCG@10: {ndcg:.6f} ({ndcg * 100:.2f} pts) | GAUC: {gauc:.6f}"
        )
        return

    scores = predict_ranker_pairs(
        model, hist, data.ranker_test_pairs, device, batch_size=args.batch_size * 2
    )
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "ranker_submission.csv")
    pl.DataFrame(
        {
            "user_id": data.ranker_test_pairs["user_id"],
            "item_id": data.ranker_test_pairs["item_id"],
            "score": scores,
        }
    ).write_csv(out_path)
    print(f"Saved {out_path} ({len(scores)} rows)")


def parse_args():
    p = argparse.ArgumentParser(
        description="HW3 training & export (PinnerSage + DCN / DCNv2)"
    )
    p.add_argument("--data", required=True, help="Путь к папке vk_lsvd_500k")
    p.add_argument("--task", choices=("pinnersage", "dcn"), required=True)
    p.add_argument("--mode", choices=("local", "final"), default="local")
    p.add_argument(
        "--out", default=".", help="Куда сохранить файл сабмита в режиме final"
    )
    # Параметры PinnerSage (Задача 2)
    p.add_argument(
        "--num-interests",
        type=int,
        default=4,
        help="Число векторов интересов K в [2, 8]",
    )
    p.add_argument(
        "--num-clusters",
        type=int,
        default=None,
        help="Число Ward-кластеров до отбора top-K (по умолч. от K до 2*K по длине истории)",
    )
    p.add_argument(
        "--max-history",
        type=int,
        default=100,
        help="Сколько последних позитивов кластеризовать",
    )
    p.add_argument(
        "--decay",
        type=float,
        default=0.1,
        help="Коэффициент затухания важности кластера",
    )
    p.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Число дней в единице времени для decay",
    )
    # Параметры DCN / DCNv2 (Задача 3)
    p.add_argument("--arch", choices=("dcn_v2", "dcn_v1", "mlp"), default="dcn_v2")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--cross-layers", type=int, default=3)
    p.add_argument("--cross-rank", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ranker-weeks", type=int, default=4)
    p.add_argument("--max-per-user", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    data = VkLsvd(args.data)
    if args.task == "pinnersage":
        run_pinnersage(data, args)
    else:
        device = pick_device(args.device)
        print(f"Using device={device}, task=dcn ({args.arch}), mode={args.mode}")
        run_dcn(data, args, device)


if __name__ == "__main__":
    main()
