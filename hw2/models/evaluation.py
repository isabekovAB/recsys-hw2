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

def prepare_targets(known, heldout, catalog):
    """союираем допустимые цели для каждого пользователя и посчитать исключения"""
    catalog = set(catalog)
    seen_by_user = known.groupby("user")["item"].agg(set).to_dict()

    # Опорой для персональных рекомендаций служит понравившаяся статья.
    anchor_rows = known[known["rating"].eq(1) & known["item"].isin(catalog)]
    users_with_anchor = set(anchor_rows["user"])

    positive_rows = heldout[heldout["rating"].eq(1)]
    positive_by_user = positive_rows.groupby("user")["item"].agg(set).to_dict()

    targets = {}
    counts = {
        "Пользователей всего": len(seen_by_user),
        "Без положительных оценок в валидации": 0,
        "Без положительной опоры в каталоге": 0,
        "Без допустимой цели": 0,
        "Положительных целей до фильтрации": 0,
        "Целей вне каталога": 0,
        "Целей уже было в известной истории": 0,
        "Целей исключено у пользователей без опоры": 0,
    }

    for user, seen in seen_by_user.items():
        positive = positive_by_user.get(user, set())
        in_catalog = positive & catalog
        eligible = in_catalog - seen

        counts["Положительных целей до фильтрации"] += len(positive)
        counts["Целей вне каталога"] += len(positive - catalog)
        counts["Целей уже было в известной истории"] += len(in_catalog & seen)

        if not positive:
            counts["Без положительных оценок в валидации"] += 1
        elif user not in users_with_anchor:
            counts["Без положительной опоры в каталоге"] += 1
            counts["Целей исключено у пользователей без опоры"] += len(eligible)
        elif not eligible:
            counts["Без допустимой цели"] += 1
        else:
            targets[user] = eligible

    counts["Пользователей в оценке"] = len(targets)
    counts["Исключено пользователей"] = len(seen_by_user) - len(targets)
    counts["Целей в оценке"] = sum(len(items) for items in targets.values())
    counts["Исключено целей"] = (
        counts["Положительных целей до фильтрации"] - counts["Целей в оценке"]
    )

    return targets, pd.Series(counts)