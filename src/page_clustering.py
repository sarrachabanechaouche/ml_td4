import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer


p_clusters = 7  
seed = 42

_cache = {}

def preprocess_text(text_series):
    """Prétraitement du texte des pages"""
    text_series = text_series.fillna("")
    text_series = text_series.str.lower()
    return text_series


def clusterize_pages(page_data, k=7):
    """
    Clusterise les pages selon leur contenu texte
    """
    if "page_clusters" in _cache:
        return _cache["page_clusters"], _cache["page_cluster_model"], _cache["page_vectorizer"]
    
    vect = TfidfVectorizer(max_features=1000, stop_words='english')
    X_pages = vect.fit_transform(preprocess_text(page_data['page_text']))
    
    km = KMeans(n_clusters=k, random_state=seed)
    page_clusters = km.fit_predict(X_pages)
    
    page_data = page_data.copy()
    page_data['cluster'] = page_clusters
    
    _cache["page_clusters"] = page_data
    _cache["page_cluster_model"] = km
    _cache["page_vectorizer"] = vect
    
    return page_data, km, vect

def train_page_cluster_predictor(page_data, vect):
    """
    Entraîne un modèle pour prédire le cluster d'une page
    à partir de son texte
    """
    X_pages = vect.transform(preprocess_text(page_data['page_text']))
    y = page_data['cluster']
    
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(X_pages, y)
    
    _cache["page_cluster_predictor"] = lr
    
    return lr


def get_page_cluster_probabilities(page_id, page_data, vect):
    """
    Obtient les probabilités d'appartenance aux clusters pour une page
    """
    lr = _cache.get("page_cluster_predictor")
    if not lr:
        raise ValueError("Page cluster predictor not trained!")
    
    page_text = page_data[page_data['page_id'] == page_id]['page_text'].values[0]
    
    X = vect.transform([preprocess_text(pd.Series([page_text]))[0]])
    
    probs = lr.predict_proba(X)[0]
    
    return probs