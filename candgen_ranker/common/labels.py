"""Определения таргетов ДЗ 3: совпадают с ДЗ 2 (бинарный позитив для кандидатогенерации и ранжирования)."""
import numpy as np


def compute_full_watch(timespent: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """Досмотр ролика (NumPy): timespent >= 0.8 * max(duration, 1)."""
    ts = np.asarray(timespent, dtype=np.float32)
    dur = np.maximum(np.asarray(duration, dtype=np.float32), 1.0)
    return ts >= 0.8 * dur


def full_watch_expr():
    """Досмотр ролика (Polars): не меньше 80% длительности (duration >= 1 с)."""
    import polars as pl

    return pl.col("timespent").cast(pl.Float32) >= 0.8 * pl.col("duration").cast(pl.Float32).clip(1)


def positive_expr():
    """Бинарный позитив (совпадает с ДЗ 2): досмотр >= 80% или like / share / bookmark, и не dislike."""
    import polars as pl

    return (full_watch_expr() | pl.col("like") | pl.col("share") | pl.col("bookmark")) & ~pl.col("dislike")
