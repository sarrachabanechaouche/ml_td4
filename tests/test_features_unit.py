import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from src.feature_engineering import build_click_features
from src.config_loader import load_config


def test_structure_features():
    click_data = pd.DataFrame({
        "user_id": [1, 2],
        "page_id": [10, 20],
        "ad_id": [100, 200],
        "timestamp": ["2024-01-01 10:00:00", "2024-01-02 09:00:00"],
        "clicked": [0, 1]
    })

    user_clusters = pd.DataFrame({
        "user_id": [1, 2],
        "cluster": [0, 1]
    })

    def fake_page_cluster_probs(page_id):
        return [0.1, 0.2, 0.7]

    features = build_click_features(click_data, user_clusters, fake_page_cluster_probs)

    expected_columns = {"user_id", "page_id", "ad_id", "clicked"}
    assert expected_columns.issubset(features.columns)


def test_user_cluster_merge():
    click_data = pd.DataFrame({
        "user_id": [1, 2],
        "page_id": [10, 20],
        "ad_id": [100, 200],
        "timestamp": ["2024-01-01 10:00:00", "2024-01-02 09:00:00"],
        "clicked": [0, 1]
    })

    user_clusters = pd.DataFrame({
        "user_id": [1, 2],
        "cluster": [0, 1]
    })

    def fake_page_cluster_probs(page_id):
        return [0.1, 0.9]

    features = build_click_features(click_data, user_clusters, fake_page_cluster_probs)

    mapping = dict(zip(user_clusters["user_id"], user_clusters["cluster"]))
    for _, row in features.iterrows():
        assert row["user_cluster"] == mapping[row["user_id"]]


def test_page_cluster_probabilities():
    config = load_config()
    p_clusters = config["parameters"]["page_clusters"]

    click_data = pd.DataFrame({
        "user_id": [1],
        "page_id": [10],
        "ad_id": [100],
        "timestamp": ["2024-01-01 10:00:00"],
        "clicked": [0]
    })

    user_clusters = pd.DataFrame({
        "user_id": [1],
        "cluster": [0]
    })

    def fake_page_cluster_probs(page_id):
        return [0.2, 0.3, 0.5][:p_clusters]

    features = build_click_features(click_data, user_clusters, fake_page_cluster_probs)

    prob_cols = [c for c in features.columns if c.startswith("page_cluster_prob_")]
    assert len(prob_cols) == p_clusters
    assert features[prob_cols].applymap(lambda x: 0 <= x <= 1).all().all()


def test_user_ads_seen_order():
    click_data = pd.DataFrame({
        "user_id": [1, 1, 1],
        "page_id": [10, 11, 12],
        "ad_id": [100, 101, 102],
        "timestamp": ["2024-01-01 10:00:00", "2024-01-01 09:00:00", "2024-01-01 11:00:00"],
        "clicked": [0, 1, 0]
    })

    user_clusters = pd.DataFrame({
        "user_id": [1],
        "cluster": [0]
    })

    def fake_page_cluster_probs(page_id):
        return [0.1, 0.2]

    features = build_click_features(click_data, user_clusters, fake_page_cluster_probs)

    grouped = features.groupby(["user_id", "page_id"])["user_ads_seen"].apply(list)
    for counts in grouped:
        assert counts == sorted(counts), "Les compteurs user_ads_seen ne sont pas croissants."
