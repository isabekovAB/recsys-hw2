from math import log2

import pandas as pd


def user_metrics(recommended, relevant, k=10):
    """считае Recall и NDCG для одного пользователя"""
    if k < 1:
        raise ValueError("k должно быть положительным")
    if not relevant:
        raise ValueError("У пользователя нет положительных целей")

    top = list(recommended)[:k]
    if len(top) != len(set(top)):
        raise ValueError("В выдаче есть повторяющиеся статьи")

    hits = 0
    dcg = 0.0

    for rank, item in enumerate(top, start=1):
        if item in relevant:
            hits += 1
            dcg += 1 / log2(rank + 1)

    ideal_hits = min(k, len(relevant))
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return {
        f"Recall@{k}": hits / len(relevant),
        f"NDCG@{k}": dcg / idcg,
    }


def evaluate(recommendations, targets, k=10):
    """усредняем метрики по всем пользователям с допустимыми целями"""
    if not targets:
        raise ValueError("Нет пользователей для оценки")

    rows = []
    for user, relevant in targets.items():
        recommended = recommendations.get(user, [])
        rows.append(user_metrics(recommended, relevant, k))

    return pd.DataFrame(rows).mean()