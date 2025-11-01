"""
Data preprocessing module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import RANDOM_STATE, TEST_SIZE, TARGET_COL

class DataPreprocessor:
    """Handles all data preprocessing steps"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def handle_missing_values(self, df):
        """Handle missing values"""
        print("Handling missing values...")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values found:\n{missing[missing > 0]}")
            
            # Fill numerical missing values with median
            for col in df.select_dtypes(include=[np.number]).columns:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)
            
            # Fill categorical missing values with mode
            for col in df.select_dtypes(include=['object']).columns:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            print("No missing values found.")
        
        return df
    
    def encode_categorical(self, df, categorical_cols, fit=True):
        """Encode categorical variables"""
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                if fit:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        unique_values = set(df_encoded[col].astype(str).unique())
                        known_values = set(self.label_encoders[col].classes_)
                        if unique_values - known_values:
                            # Replace unseen with most common
                            most_common = df_encoded[col].mode()[0]
                            df_encoded[col] = df_encoded[col].astype(str).replace(
                                list(unique_values - known_values), most_common
                            )
                        df_encoded[col] = self.label_encoders[col].transform(
                            df_encoded[col].astype(str)
                        )
        
        return df_encoded
    
    def prepare_features(self, df, categorical_cols, numerical_cols, target_col, fit=True):
        """Prepare features for modeling"""
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df, categorical_cols, fit=fit)
        
        # Prepare feature matrix
        feature_cols = categorical_cols + numerical_cols
        
        # Remove customer_id if present
        if 'customer_id' in df.columns:
            df = df.drop('customer_id', axis=1)
        
        X = df[feature_cols].copy()
        
        # Encode target variable if it's categorical
        if target_col in df.columns:
            y = df[target_col]
            if y.dtype == 'object':
                le_target = LabelEncoder()
                y = le_target.fit_transform(y)
                if fit:
                    self.label_encoders[target_col] = le_target
        else:
            y = None
        
        if fit:
            self.feature_names = list(X.columns)
        
        return X, y
    
    def split_data(self, X, y):
        """Split data into train and test sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, 
            stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test, fit=True):
        """Scale numerical features"""
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            X_train_scaled = self.scaler.transform(X_train)
        
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
