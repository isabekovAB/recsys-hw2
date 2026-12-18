def recommend_popular(history, known, catalog, k=10):
    """вернём до k популярных непросмотренных статей для каждого пользователя"""
    if k < 1:
        raise ValueError("k должно быть положительным")

    positive = history.loc[history["rating"].eq(1), "item"]
    likes = positive.value_counts().to_dict()

    # При одинаковом числе лайков первой идёт статья с меньшим ID.
    ordered_items = sorted(
        catalog,
        key=lambda item: (-likes.get(item, 0), item),
    )

    recommendations = {}

    for user, group in known.groupby("user", sort=False):
        seen = set(group["item"])
        top = []

        for item in ordered_items:
            if item in seen:
                continue

            top.append(item)
            if len(top) == k:
                break

        recommendations[user] = top

    return recommendations