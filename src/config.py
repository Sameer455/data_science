"""
Configuration file for the data science project
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'notebooks')

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature engineering
CATEGORICAL_COLS = ['gender', 'partner', 'dependents', 'phone_service', 
                   'multiple_lines', 'internet_service', 'online_security',
                   'online_backup', 'device_protection', 'tech_support',
                   'streaming_tv', 'streaming_movies', 'contract',
                   'paperless_billing', 'payment_method']

NUMERICAL_COLS = ['tenure', 'monthly_charges', 'total_charges']

TARGET_COL = 'churn'
