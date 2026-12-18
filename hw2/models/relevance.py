import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


FEATURES = [
    "graph_score",
    "content_score",
    "cooccurrence",
    "anchor_support",
    "candidate_support",
]


def body_similarity(pairs, meta, seed=42):
    """близость основных текстов для уже построенных пар статей"""
    items = meta.index
    source = items.get_indexer(pairs["source"])
    candidate = items.get_indexer(pairs["candidate"])

    if (source < 0).any() or (candidate < 0).any():
        raise ValueError("Для части статей нет строки в таблице метаданных")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
        max_df=0.8,
        max_features=30_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    words = vectorizer.fit_transform(meta["content"].fillna(""))

    encoder = TruncatedSVD(n_components=48, n_iter=5, random_state=seed)
    embeddings = normalize(encoder.fit_transform(words))

    has_text = words.getnnz(axis=1) > 0
    scores = np.full(len(pairs), np.nan, dtype=np.float32)

    for start in range(0, len(pairs), 2048):
        end = min(start + 2048, len(pairs))
        a = source[start:end]
        b = candidate[start:end]

        lexical = np.asarray(words[a].multiply(words[b]).sum(axis=1)).ravel()
        semantic = np.einsum("ij,ij->i", embeddings[a], embeddings[b])
        values = 0.4 * lexical + 0.6 * np.clip(semantic, 0, 1)

        values[~(has_text[a] & has_text[b])] = np.nan
        scores[start:end] = values

    return scores

def fit_relevance_filter(pairs, meta, seed=42):
    """добавим к i2i-парам текстовую метку, прогноз модели и решение фильтра"""
    result = pairs.reset_index(drop=True).copy()

    # A → B и B → A должны целиком попасть либо в обучение, либо в контроль.
    source = result["source"].to_numpy()
    candidate = result["candidate"].to_numpy()
    endpoints = pd.DataFrame({
        "first": np.minimum(source, candidate),
        "second": np.maximum(source, candidate),
    })
    hashes = pd.util.hash_pandas_object(endpoints, index=False).to_numpy()
    holdout = (hashes ^ np.uint64(seed)) % 5 == 0

    similarity = body_similarity(result, meta, seed)
    labelled = np.isfinite(similarity)
    train_mask = labelled & ~holdout
    control_mask = labelled & holdout

    if not train_mask.any() or not control_mask.any():
        raise ValueError("Для проверки нужны размеченные пары в обеих частях")

    label_threshold = np.quantile(similarity[train_mask], 0.75)
    labels = np.full(len(result), -1, dtype=np.int8)
    labels[labelled] = (similarity[labelled] >= label_threshold).astype(np.int8)

    train_rows = np.flatnonzero(train_mask)
    if len(train_rows) > 150_000:
        rng = np.random.default_rng(seed)
        train_rows = rng.choice(train_rows, size=150_000, replace=False)

    model = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(result.loc[train_rows, FEATURES], labels[train_rows])
    relevance = model.predict_proba(result[FEATURES])[:, 1]

    # Заранее выбранная цель — оставить около 70% обучающих пар.
    filter_threshold = np.quantile(relevance[train_mask], 0.30)

    result["rel_label"] = labels
    result["rel_holdout"] = control_mask
    result["relevance"] = relevance
    result["keep"] = relevance >= filter_threshold

    info = {
        "Обучающих пар с текстовой меткой": int(train_mask.sum()),
        "Пар использовано для обучения модели": len(train_rows),
        "Контрольных пар с текстовой меткой": int(control_mask.sum()),
        "Пар без текстовой метки": int((~labelled).sum()),
        "Порог текстовой метки": float(label_threshold),
        "Порог фильтра": float(filter_threshold),
    }
    return result, info