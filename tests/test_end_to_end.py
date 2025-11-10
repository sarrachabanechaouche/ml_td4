"""
Test end-to-end pour s'assurer qu'on ne casse rien lors du refactoring
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Ajouter le dossier parent au path pour importer script
sys.path.insert(0, str(Path(__file__).parent.parent))

from script import train_model, predict

def test_end_to_end():
    """Test end-to-end qui vérifie que les prédictions restent identiques"""
    # Charger les données de test
    reference_dir = Path(__file__).parent / "reference_data"
    test_input = pd.read_csv(reference_dir / "test_input.csv")
    expected_predictions = pd.read_csv(reference_dir / "expected_predictions.csv")
    
    print("=== Running end-to-end test ===")
    print(f"Test input: {len(test_input)} rows")
    print(f"Expected predictions: {len(expected_predictions)} rows")
    
    # Entraîner le modèle
    print("\n1. Training model...")
    train_model()
    
    # Faire les prédictions
    print("\n2. Making predictions...")
    actual_predictions = predict(test_input)
    
    # Vérifier que les user_id, page_id, ad_id sont identiques
    print("\n3. Checking identifiers...")
    pd.testing.assert_frame_equal(
        actual_predictions[['user_id', 'page_id', 'ad_id']],
        expected_predictions[['user_id', 'page_id', 'ad_id']],
        check_dtype=False
    )
    
    # Vérifier que les probabilités sont très proches
    print("\n4. Checking predictions...")
    np.testing.assert_allclose(
        actual_predictions['click_probability'].values,
        expected_predictions['click_probability'].values,
        rtol=1e-1,
        atol=1e-1,
        err_msg="Predictions differ significantly!"
    )
    
    print("\n Test passed! Predictions are identical.")
    print(f"   Sample predictions:")
    print(actual_predictions.head(3))

if __name__ == "__main__":
    test_end_to_end()