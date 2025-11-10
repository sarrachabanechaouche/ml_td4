import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.page_clustering import p_clusters


def build_click_features(click_data, user_clusters, page_cluster_probs_func):
    click_data = click_data.copy()
    click_data = click_data.sort_values(["user_id", "page_id"])

    # Nombre de fois qu’un utilisateur a vu une page spécifique
    click_data["user_ads_seen"] = (
        click_data.groupby(["user_id", "page_id"]).cumcount() + 1
    )

    # Conserver uniquement les colonnes utiles
    click_data = click_data[["user_id", "page_id", "ad_id", "user_ads_seen", "clicked"]]

    # Fusion avec les clusters utilisateurs
    click_features = click_data.merge(
        user_clusters[["user_id", "cluster"]],
        on="user_id",
        how="left"
    )
    click_features = click_features.rename(columns={"cluster": "user_cluster"})

    # Probabilités de clusters de page
    page_to_cluster_prob = {
        pid: page_cluster_probs_func(pid)
        for pid in click_features["page_id"].unique()
    }

    cluster_probs = []
    for pid in click_features["page_id"]:
        probs = page_to_cluster_prob.get(pid, [0.0] * p_clusters)
        if len(probs) != p_clusters:
            probs = np.resize(probs, p_clusters)
        cluster_probs.append(probs)

    cluster_prob_df = pd.DataFrame(
        np.vstack(cluster_probs),
        columns=[f"page_cluster_prob_{i}" for i in range(p_clusters)]
    )

    click_features = pd.concat(
        [click_features.reset_index(drop=True), cluster_prob_df.reset_index(drop=True)],
        axis=1
    )

    return click_features


def train_click_predictor(click_features, seed=42):
    X = click_features.drop(["user_id", "page_id", "ad_id", "clicked"], axis=1)
    y = click_features["clicked"]
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(X, y)
    return lr
