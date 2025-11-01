"""
Prediction script - Load model and make predictions on new data
"""
import sys
import os
import pandas as pd
import numpy as np
import joblib

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODELS_DIR
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from config import CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL

def load_model(model_path=None, model_name='random_forest'):
    """Load a trained model"""
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print(f"Model loaded from: {model_path}")
    return model

def predict_churn(df, model_path=None, model_name='random_forest'):
    """
    Predict churn for new customers
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with customer data
    model_path : str, optional
        Path to trained model
    model_name : str, optional
        Name of model file (without .pkl extension)
    
    Returns:
    --------
    predictions : numpy.ndarray
        Churn predictions (0 = No, 1 = Yes)
    probabilities : numpy.ndarray
        Churn probabilities
    """
    # Load model
    model = load_model(model_path, model_name)
    
    # Feature engineering
    feature_engineer = FeatureEngineer()
    df_engineered = feature_engineer.engineer_features(df.copy())
    
    # Update categorical columns
    new_categorical = [col for col in df_engineered.select_dtypes(include=['object']).columns 
                      if col not in CATEGORICAL_COLS and col != TARGET_COL and col != 'customer_id']
    all_categorical = CATEGORICAL_COLS + new_categorical
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    
    # Prepare features
    X, _ = preprocessor.prepare_features(
        df_engineered, all_categorical, NUMERICAL_COLS, TARGET_COL, fit=False
    )
    
    # Scale features
    # Note: In production, you would save/load the scaler
    # For this example, we'll just use the model predictions
    
    # Make predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Create results DataFrame
    results = df.copy()
    results['churn_prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
    if probabilities is not None:
        results['churn_probability'] = probabilities
    
    return results, predictions, probabilities

if __name__ == "__main__":
    # Example usage
    print("Prediction Script")
    print("="*60)
    print("\nExample: Create sample data for prediction")
    
    # Create sample data
    sample_data = {
        'customer_id': ['CUST_00001', 'CUST_00002'],
        'gender': ['Male', 'Female'],
        'senior_citizen': [0, 1],
        'partner': ['Yes', 'No'],
        'dependents': ['No', 'Yes'],
        'tenure': [12, 45],
        'phone_service': ['Yes', 'Yes'],
        'multiple_lines': ['Yes', 'No'],
        'internet_service': ['Fiber optic', 'DSL'],
        'online_security': ['No', 'Yes'],
        'online_backup': ['Yes', 'No'],
        'device_protection': ['No', 'Yes'],
        'tech_support': ['No', 'Yes'],
        'streaming_tv': ['Yes', 'No'],
        'streaming_movies': ['Yes', 'No'],
        'contract': ['Month-to-month', 'Two year'],
        'paperless_billing': ['Yes', 'No'],
        'payment_method': ['Electronic check', 'Credit card (automatic)'],
        'monthly_charges': [95.50, 65.20],
        'total_charges': [1146.00, 2934.00]
    }
    
    df_sample = pd.DataFrame(sample_data)
    print(f"\nSample data shape: {df_sample.shape}")
    print(df_sample.head())
    
    try:
        results, predictions, probabilities = predict_churn(df_sample)
        print("\n" + "="*60)
        print("Predictions:")
        print("="*60)
        print(results[['customer_id', 'churn_prediction', 'churn_probability']])
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please train the model first by running: python src/main.py")
