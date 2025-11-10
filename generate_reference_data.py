
import pandas as pd
import numpy as np
from pathlib import Path
from script import train_model, predict, get_data

# Charger les données
get_data()

# Créer un petit dataset de test (15 lignes)
click_data = pd.read_csv(Path("data") / "raw" / "td4" / "click_data_test.csv")

# Prendre les 15 premières lignes comme test dataset
test_data = click_data[['user_id', 'page_id', 'ad_id']].head(15)

print("Test data:")
print(test_data)

# Entraîner le modèle
print("\n=== Training model ===")
train_model()

# Faire les prédictions
print("\n=== Making predictions ===")
predictions = predict(test_data)

print("\nPredictions:")
print(predictions)

# Sauvegarder les données de référence
reference_dir = Path("tests") / "reference_data"
reference_dir.mkdir(parents=True, exist_ok=True)

test_data.to_csv(reference_dir / "test_input.csv", index=False)
predictions.to_csv(reference_dir / "expected_predictions.csv", index=False)

print(f"\n Reference data saved in {reference_dir}")
print(f"   - test_input.csv: {len(test_data)} rows (15 lignes)")
print(f"   - expected_predictions.csv: {len(predictions)} rows (15 prédictions)")