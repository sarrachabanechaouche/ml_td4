import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils import check_random_state
from src.data_loader import get_data
from src.page_clustering import (
    clusterize_pages,
    train_page_cluster_predictor,
    get_page_cluster_probabilities,
    p_clusters,
)
from src.user_clustering import (
    process_user_data,
    clusterize_users,
    u_clusters,
)
from src.feature_engineering import (
    build_click_features,
    train_click_predictor,
)
from src.config_loader import load_config


config = load_config()
models_cfg = config["models"]
params = config["parameters"]
MODELS_DIR = Path(models_cfg["folder"])
MODELS_DIR.mkdir(parents=True, exist_ok=True)
seed = params["seed"]
rng = check_random_state(seed)


def save_models(page_cache, user_cache, click_predictor):
    with open(MODELS_DIR / models_cfg["page_cluster_model"], "wb") as f:
        pickle.dump(page_cache["page_cluster_model"], f)
    with open(MODELS_DIR / models_cfg["page_vectorizer"], "wb") as f:
        pickle.dump(page_cache["page_vectorizer"], f)
    with open(MODELS_DIR / models_cfg["page_cluster_predictor"], "wb") as f:
        pickle.dump(page_cache["page_cluster_predictor"], f)
    with open(MODELS_DIR / models_cfg["user_cluster_model"], "wb") as f:
        pickle.dump(user_cache["user_cluster_model"], f)
    with open(MODELS_DIR / models_cfg["click_predictor"], "wb") as f:
        pickle.dump(click_predictor, f)
    with open(MODELS_DIR / "page_data_clustered.pkl", "wb") as f:
        pickle.dump(page_cache["page_data_clustered"], f)


def load_models():
    models = {}
    with open(MODELS_DIR / models_cfg["page_cluster_model"], "rb") as f:
        models["page_cluster_model"] = pickle.load(f)
    with open(MODELS_DIR / models_cfg["page_vectorizer"], "rb") as f:
        models["page_vectorizer"] = pickle.load(f)
    with open(MODELS_DIR / models_cfg["page_cluster_predictor"], "rb") as f:
        models["page_cluster_predictor"] = pickle.load(f)
    with open(MODELS_DIR / models_cfg["user_cluster_model"], "rb") as f:
        models["user_cluster_model"] = pickle.load(f)
    with open(MODELS_DIR / models_cfg["click_predictor"], "rb") as f:
        models["click_predictor"] = pickle.load(f)
    with open(MODELS_DIR / "page_data_clustered.pkl", "rb") as f:
        models["page_data_clustered"] = pickle.load(f)
    return models


def train_model():
    print("Starting ad prediction system...")
    np.random.seed(seed)

    data = get_data(config)
    user_data = data["user_data"]
    page_data = data["page_data"]
    bid_data = data["bid_requests_train"]
    click_data = data["click_data_train"]

    print("\n== Building page clusters ==")
    page_data_clustered, km_pages, vect = clusterize_pages(page_data, k=p_clusters)
    km_pages.random_state = seed
    km_pages.n_init = 10

    print("\n== Training page cluster predictor ==")
    page_cluster_predictor = train_page_cluster_predictor(page_data_clustered, vect)

    print("\n== Building user clusters ==")
    user_processed = process_user_data(user_data, bid_data)
    user_clusters, km_users = clusterize_users(user_processed, k=u_clusters)
    km_users.random_state = seed
    km_users.n_init = 10

    print("\n== Training click predictor ==")

    def get_probs(page_id):
        return get_page_cluster_probabilities(page_id, page_data_clustered, vect)

    click_features = build_click_features(click_data, user_clusters, get_probs)
    click_predictor = train_click_predictor(click_features, seed=seed)

    print("\n== Saving models ==")
    page_cache = {
        "page_cluster_model": km_pages,
        "page_vectorizer": vect,
        "page_cluster_predictor": page_cluster_predictor,
        "page_data_clustered": page_data_clustered,
    }
    user_cache = {"user_cluster_model": km_users}
    save_models(page_cache, user_cache, click_predictor)

    print("\nDone training!")
    return click_predictor


def predict(test_data):
    models = load_models()
    page_data_clustered = models["page_data_clustered"]
    vectorizer = models["page_vectorizer"]
    click_predictor = models["click_predictor"]

    data = get_data(config)
    user_data = data["user_data"]
    bid_data = data["bid_requests_train"]
    user_processed = process_user_data(user_data, bid_data)
    user_clusters, _ = clusterize_users(user_processed, k=u_clusters)

    def get_probs(page_id):
        return get_page_cluster_probabilities(page_id, page_data_clustered, vectorizer)

    test_data = test_data.copy()
    test_data["clicked"] = 0
    click_features = build_click_features(test_data, user_clusters, get_probs)

    X = click_features.drop(["user_id", "page_id", "ad_id", "clicked"], axis=1, errors="ignore")
    probs = click_predictor.predict_proba(X)[:, 1]

    predictions = test_data[["user_id", "page_id", "ad_id"]].copy()
    predictions["click_probability"] = probs
    return predictions


def evaluate_model():
    models = load_models()
    data = get_data(config)
    click_data = data["click_data_train"]

    msk = np.random.RandomState(seed).rand(len(click_data)) < 0.8
    train = click_data[msk]
    test = click_data[~msk]

    X_train = train.drop(["user_id", "page_id", "ad_id", "clicked"], axis=1, errors="ignore")
    y_train = train["clicked"]

    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(X_train, y_train)

    X_test = test.drop(["user_id", "page_id", "ad_id", "clicked"], axis=1, errors="ignore")
    y_test = test["clicked"]

    y_pred = lr.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.4f}")


def main():
    train_model()
    print("\n== Evaluating model ==")
    evaluate_model()


if __name__ == "__main__":
    main()
