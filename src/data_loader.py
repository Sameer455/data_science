"""
Data loading and generation module
"""
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import os
from config import DATA_DIR

def generate_sample_data(n_samples=7043, random_state=42):
    """
    Generate synthetic customer churn dataset
    """
    np.random.seed(random_state)
    
    # Create base features
    data = {
        'customer_id': [f'CUST_{i:05d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'senior_citizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'partner': np.random.choice(['Yes', 'No'], n_samples),
        'dependents': np.random.choice(['Yes', 'No'], n_samples),
        'tenure': np.random.randint(0, 73, n_samples),
        'phone_service': np.random.choice(['Yes', 'No'], n_samples),
        'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
        'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'paperless_billing': np.random.choice(['Yes', 'No'], n_samples),
        'payment_method': np.random.choice(['Electronic check', 'Mailed check', 
                                           'Bank transfer (automatic)', 
                                           'Credit card (automatic)'], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate monthly charges based on services
    monthly_charges = []
    for idx, row in df.iterrows():
        base = 20
        if row['internet_service'] == 'DSL':
            base += 30
        elif row['internet_service'] == 'Fiber optic':
            base += 45
        
        if row['phone_service'] == 'Yes':
            base += 20
        if row['multiple_lines'] == 'Yes':
            base += 10
        
        if row['online_security'] == 'Yes':
            base += 5
        if row['online_backup'] == 'Yes':
            base += 5
        if row['device_protection'] == 'Yes':
            base += 5
        if row['tech_support'] == 'Yes':
            base += 5
        if row['streaming_tv'] == 'Yes':
            base += 10
        if row['streaming_movies'] == 'Yes':
            base += 10
        
        monthly_charges.append(base + np.random.uniform(-5, 15))
    
    df['monthly_charges'] = np.round(monthly_charges, 2)
    
    # Calculate total charges (tenure * monthly_charges with some variance)
    df['total_charges'] = (df['tenure'] * df['monthly_charges'] * 
                          (1 + np.random.uniform(-0.1, 0.1, n_samples))).round(2)
    
    # Some customers have no total charges if they just joined
    df.loc[df['tenure'] == 0, 'total_charges'] = 0
    
    # Generate churn based on features (realistic patterns)
    churn_prob = []
    for idx, row in df.iterrows():
        prob = 0.1  # base churn rate
        
        # Higher churn for month-to-month contracts
        if row['contract'] == 'Month-to-month':
            prob += 0.3
        elif row['contract'] == 'One year':
            prob += 0.1
        
        # Higher churn for electronic check payment
        if row['payment_method'] == 'Electronic check':
            prob += 0.15
        
        # Higher churn for high monthly charges
        if row['monthly_charges'] > 70:
            prob += 0.1
        
        # Lower tenure increases churn
        if row['tenure'] < 12:
            prob += 0.2
        elif row['tenure'] > 50:
            prob -= 0.15
        
        # Fiber optic customers churn more (high expectations)
        if row['internet_service'] == 'Fiber optic':
            prob += 0.1
        
        # No online security increases churn
        if row['online_security'] == 'No' and row['internet_service'] != 'No':
            prob += 0.05
        
        churn_prob.append(min(prob, 0.95))
    
    # Generate churn labels
    df['churn'] = (np.random.rand(n_samples) < churn_prob).astype(int)
    df['churn'] = df['churn'].map({1: 'Yes', 0: 'No'})
    
    return df

def load_data(file_path=None, generate_if_missing=True):
    """
    Load dataset from file or generate if missing
    """
    if file_path is None:
        file_path = os.path.join(DATA_DIR, 'churn_data.csv')
    
    if os.path.exists(file_path):
        print(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
    elif generate_if_missing:
        print("Data file not found. Generating sample data...")
        df = generate_sample_data()
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(file_path, index=False)
        print(f"Generated data saved to {file_path}")
    else:
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    return df

if __name__ == "__main__":
    # Generate and save sample data
    df = load_data()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDataset info:")
    print(df.info())
    print(f"\nChurn distribution:")
    print(df['churn'].value_counts())
    print(f"\nChurn rate: {df['churn'].value_counts(normalize=True)['Yes']:.2%}")
