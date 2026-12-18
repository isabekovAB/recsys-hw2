import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .evaluation import user_metrics


FEATURES = [
    "relevance",
    "graph_score",
    "content_score",
    "cooccurrence",
    "anchor_support",
    "candidate_support",
    "source_approval",
    "candidate_approval",
    "candidate_log_count",
]


def observed_pairs(kept_pairs, known, heldout):
    """найдём явные оценки кандидатов для каждой пары пользователь/опора"""
    neighbors = kept_pairs.groupby("source")["candidate"].agg(set).to_dict()
    seen_by_user = known.groupby("user")["item"].agg(set).to_dict()

    liked = known.loc[known["rating"].eq(1)]
    anchors_by_user = liked.groupby("user")["item"].agg(set).to_dict()

    rows = []
    binary = heldout.loc[heldout["rating"].isin([0, 1])]

    for user, group in binary.groupby("user", sort=False):
        seen = seen_by_user.get(user, set())
        ratings = {
            item: int(rating)
            for item, rating in zip(group["item"], group["rating"])
            if item not in seen
        }

        for source in sorted(anchors_by_user.get(user, set())):
            candidates = neighbors.get(source, set())
            for candidate in sorted(candidates.intersection(ratings)):
                rows.append((user, source, candidate, ratings[candidate]))

    return pd.DataFrame.from_records(
        rows, columns=["user", "source", "candidate", "rating"]
    )

def group_scores(val_groups, k=10):
    """сравним два порядка на одинаковых оценённых кандидатах каждой группы"""
    group_keys = ["user", "source"]
    positives = val_groups.loc[val_groups["rating"].eq(1)]
    relevant_by_group = (
        positives.groupby(group_keys)["candidate"].agg(set).to_dict()
    )

    result = (
        val_groups.groupby(group_keys)["rating"]
        .agg(n_candidates="size", n_positive="sum")
    )
    result = result.loc[result["n_positive"] > 0].copy()

    for score in ["relevance", "attraction"]:
        ordered = val_groups.sort_values(
            ["user", "source", score, "candidate"],
            ascending=[True, True, False, True],
        )

        values = {}
        for key, group in ordered.groupby(group_keys, sort=False):
            if key in relevant_by_group:
                metrics = user_metrics(
                    group["candidate"].tolist(), relevant_by_group[key], k
                )
                values[key] = metrics[f"NDCG@{k}"]

        result[score] = [values[key] for key in result.index]

    return result

def add_history_features(kept_pairs, history):
    """статистика оценок исходной статьи и кандидата"""
    result = kept_pairs.copy()

    stats = history.groupby("item")["rating"].agg(["sum", "count"])
    global_rate = history["rating"].mean()
    approval = (stats["sum"] + 10 * global_rate) / (stats["count"] + 10)

    result["source_approval"] = result["source"].map(approval).fillna(global_rate)
    result["candidate_approval"] = result["candidate"].map(approval).fillna(global_rate)

    candidate_count = result["candidate"].map(stats["count"]).fillna(0)
    result["candidate_log_count"] = np.log1p(candidate_count)
    return result


def fit_attraction(scored_pairs, history, train, seed=42):
    """обучение бустинга на явных оценках кандидатов"""
    kept = scored_pairs.loc[scored_pairs["keep"]].copy()
    kept = add_history_features(kept, history)

    observations = observed_pairs(kept, history, train)
    training = observations.merge(
        kept[["source", "candidate", *FEATURES]],
        on=["source", "candidate"],
        how="left",
        validate="many_to_one",
    )

    if training["rating"].nunique() != 2:
        raise ValueError("Для обучения нужны оценки обоих классов: 0 и 1")

    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.07,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(training[FEATURES], training["rating"])
    kept["attraction"] = model.predict_proba(kept[FEATURES])[:, 1]

    return kept, observations

def recommend_i2i(pairs, known, score_column, k=10):
    """Собрать персональный top-k по лучшему баллу кандидата среди опор."""
    neighbors = {}
    for source, group in pairs.groupby("source", sort=False):
        neighbors[source] = list(zip(group["candidate"], group[score_column]))

    recommendations = {}

    for user, group in known.groupby("user", sort=False):
        seen = set(group["item"])
        anchors = group.loc[group["rating"].eq(1), "item"]
        scores = {}

        for source in anchors:
            for candidate, score in neighbors.get(source, []):
                if candidate in seen:
                    continue
                if candidate not in scores or score > scores[candidate]:
                    scores[candidate] = score

        recommendations[user] = sorted(
            scores, key=lambda item: (-scores[item], item)
        )[:k]

    return recommendations