import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def like_matrix(history, items):
    """строки это читатели, столбцы это статьи, единица означает лайк"""
    positive = history.loc[
        history["rating"].eq(1) & history["item"].isin(items),
        ["user", "item"],
    ].drop_duplicates()

    user_rows, users = pd.factorize(positive["user"], sort=True)
    item_cols = items.get_indexer(positive["item"])

    return sparse.csr_matrix(
        (np.ones(len(positive), dtype=np.float32), (user_rows, item_cols)),
        shape=(len(users), len(items)),
    )


def strongest_neighbors(scores, k):
    """индексы до k кандидатов с положительным баллом"""
    candidates = np.flatnonzero(scores > 0)
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order[:k]]

def build_i2i(history, catalog, meta, k=80, beta=0.3):
    """построим до k соседей каждой статьи каталога"""
    items = pd.Index(sorted(catalog), name="item")
    likes = like_matrix(history, items)

    item_users = likes.T.tocsr()
    support = np.asarray(likes.sum(axis=0)).ravel()
    popularity_penalty = np.maximum(support, 1) ** (-beta)

    item_to_user = normalize(item_users, norm="l1")
    user_to_item = normalize(likes, norm="l1")

    titles = meta.reindex(items)["title"].fillna("")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
        ngram_range=(1, 2),
        max_features=40_000,
        max_df=0.8,
        sublinear_tf=True,
        dtype=np.float32,
    )
    title_vectors = vectorizer.fit_transform(titles)
    rows = []

    # Считаем соседей блоками, чтобы ограничить расход памяти.
    for start in range(0, len(items), 64):
        end = min(start + 64, len(items))

        graph = (item_to_user[start:end] @ user_to_item).toarray()
        graph *= popularity_penalty
        text = (title_vectors[start:end] @ title_vectors.T).toarray()
        common = (item_users[start:end] @ likes).toarray()

        for offset, source in enumerate(range(start, end)):
            graph[offset, source] = 0
            text[offset, source] = 0

            graph_ids = strongest_neighbors(graph[offset], k)
            text_ids = strongest_neighbors(text[offset], k)

            fusion = {}
            for neighbors in (graph_ids, text_ids):
                for rank, candidate in enumerate(neighbors, start=1):
                    fusion[candidate] = fusion.get(candidate, 0.0) + 1 / (60 + rank)

            selected = sorted(fusion, key=lambda i: (-fusion[i], i))[:k]

            for candidate in selected:
                rows.append((
                    items[source],
                    items[candidate],
                    fusion[candidate],
                    graph[offset, candidate],
                    text[offset, candidate],
                    int(common[offset, candidate]),
                    int(support[source]),
                    int(support[candidate]),
                ))

    return pd.DataFrame.from_records(rows, columns=[
        "source", "candidate", "retrieval_score", "graph_score",
        "content_score", "cooccurrence", "anchor_support", "candidate_support",
    ])

def candidate_lists(scored_pairs, known, catalog, m=100):
    """соберём персональные пулы до и после фильтра при общем лимите m"""
    catalog = set(catalog)
    ordered = scored_pairs.sort_values(
        ["source", "retrieval_score", "candidate"],
        ascending=[True, False, True],
    )

    neighbors = {}
    for source, group in ordered.groupby("source", sort=False):
        items = []
        columns = group[["candidate", "keep"]]
        for rank, (candidate, keep) in enumerate(
            columns.itertuples(index=False, name=None), start=1
        ):
            items.append((candidate, 1 / (60 + rank), keep))
        neighbors[source] = items

    before = {}
    after = {}

    for user, group in known.groupby("user", sort=False):
        seen = set(group["item"])
        anchors = set(group.loc[group["rating"].eq(1), "item"]) & catalog
        raw_scores = {}
        kept_scores = {}

        for source in sorted(anchors):
            for item, weight, keep in neighbors.get(source, []):
                if item in seen:
                    continue

                raw_scores[item] = raw_scores.get(item, 0.0) + weight
                if keep:
                    kept_scores[item] = kept_scores.get(item, 0.0) + weight

        before[user] = sorted(
            raw_scores, key=lambda item: (-raw_scores[item], item)
        )[:m]
        after[user] = sorted(
            kept_scores, key=lambda item: (-kept_scores[item], item)
        )[:m]

    return before, after