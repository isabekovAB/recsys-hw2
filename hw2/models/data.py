import csv
import gzip
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd


def user_seed(user_id, seed, purpose):
    text = f"{purpose}/{seed}/{user_id}"
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def parse_ratings(value):
    # В архиве словари записаны с одинарными кавычками вокруг числовых ID.
    return json.loads(value.replace("'", '"'))


def ratings_frame(rows):
    frame = pd.DataFrame.from_records(rows, columns=["user", "item", "rating"])
    return frame.astype({"user": "int64", "item": "int64", "rating": "int8"})




def select_users(ratings_path, n_users=1000, seed=42):
    counts = {
        "users": 0,
        "eligible_users": 0,
        "train_interactions": 0,
        "test_interactions": 0,
    }
    all_items = set()

    def candidates():
        with gzip.open(ratings_path, "rt", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                user_id = int(row["userId"])
                train = parse_ratings(row["trainRatings"])
                test = parse_ratings(row["testRatings"])

                counts["users"] += 1
                counts["train_interactions"] += len(train)
                counts["test_interactions"] += len(test)
                all_items.update(train.keys())
                all_items.update(test.keys())

                if len(train) < 10 or sum(value == 1 for value in train.values()) < 2:
                    continue

                counts["eligible_users"] += 1
                yield (
                    user_seed(user_id, seed, "sample"),
                    user_id,
                    row["trainRatings"],
                    row["testRatings"],
                )

    sample = heapq.nsmallest(n_users, candidates(), key=lambda row: (row[0], row[1]))
    counts["items"] = len(all_items)
    return sample, counts




def load_data(data_dir, n_users=1000, max_items=6000, seed=42):
    ratings_path = Path(data_dir) / "zen_dataset" / "user_ratings.gz"
    csv.field_size_limit(64 * 1024 * 1024)

    sample, raw_counts = select_users(ratings_path, n_users, seed)
    parts = {"history": [], "train": [], "validation": [], "test": []}

    for _, user_id, train_text, test_text in sample:
        ratings = parse_ratings(train_text)
        events = sorted((int(item), rating) for item, rating in ratings.items())

        rng = np.random.default_rng(user_seed(user_id, seed, "split"))
        order = rng.permutation(len(events))
        history_end = len(events) * 70 // 100
        train_end = len(events) * 85 // 100

        for name, indices in (
            ("history", order[:history_end]),
            ("train", order[history_end:train_end]),
            ("validation", order[train_end:]),
        ):
            for index in indices:
                item, rating = events[index]
                parts[name].append((user_id, item, rating))

        for item, rating in parse_ratings(test_text).items():
            parts["test"].append((user_id, int(item), rating))

    frames = {name: ratings_frame(rows) for name, rows in parts.items()}

    frequency = (
        frames["history"]
        .groupby("item")
        .size()
        .rename("events")
        .reset_index()
        .sort_values(["events", "item"], ascending=[False, True])
    )
    catalog = pd.Index(frequency["item"].head(max_items), name="item")
    return frames, catalog, raw_counts

def load_metadata(data_dir, catalog):
    """загрузить заголовок и начало текста для статей из каталогаз"""
    path = Path(data_dir) / "zen_dataset" / "item_meta.gz"
    wanted = set(catalog)
    rows = []

    csv.field_size_limit(64 * 1024 * 1024)

    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            item = int(row["itemId"])
            if item in wanted:
                rows.append((item, row["title"], row["content"][:1200]))

    meta = pd.DataFrame(rows, columns=["item", "title", "content"])
    return meta.set_index("item").reindex(catalog).fillna("")