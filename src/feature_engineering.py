"""
Feature engineering module
"""
import pandas as pd
import numpy as np

class FeatureEngineer:
    """Handles feature engineering tasks"""
    
    def __init__(self):
        pass
    
    def create_interaction_features(self, df):
        """Create interaction features"""
        df_new = df.copy()
        
        # High value customer (high tenure and high monthly charges)
        if 'tenure' in df_new.columns and 'monthly_charges' in df_new.columns:
            df_new['high_value_customer'] = (
                (df_new['tenure'] > df_new['tenure'].median()) & 
                (df_new['monthly_charges'] > df_new['monthly_charges'].median())
            ).astype(int)
        
        # Total value per month
        if 'total_charges' in df_new.columns and 'tenure' in df_new.columns:
            df_new['avg_monthly_value'] = np.where(
                df_new['tenure'] > 0,
                df_new['total_charges'] / df_new['tenure'],
                df_new['monthly_charges']
            )
        
        # Service count
        service_cols = ['phone_service', 'internet_service', 'online_security',
                       'online_backup', 'device_protection', 'tech_support',
                       'streaming_tv', 'streaming_movies']
        
        service_cols_present = [col for col in service_cols if col in df_new.columns]
        if service_cols_present:
            df_new['num_services'] = df_new[service_cols_present].apply(
                lambda x: (x != 'No') & (x != 'No internet service') & (x != 'No phone service')
            ).sum(axis=1)
        
        return df_new
    
    def create_binned_features(self, df):
        """Create binned categorical features"""
        df_new = df.copy()
        
        # Bin tenure
        if 'tenure' in df_new.columns:
            df_new['tenure_group'] = pd.cut(
                df_new['tenure'],
                bins=[0, 12, 24, 48, 100],
                labels=['0-12', '13-24', '25-48', '49+']
            )
            df_new['tenure_group'] = df_new['tenure_group'].astype(str)
        
        # Bin monthly charges
        if 'monthly_charges' in df_new.columns:
            df_new['monthly_charges_group'] = pd.cut(
                df_new['monthly_charges'],
                bins=[0, 35, 70, 100, 200],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
            df_new['monthly_charges_group'] = df_new['monthly_charges_group'].astype(str)
        
        return df_new
    
    def engineer_features(self, df):
        """Main feature engineering function"""
        print("Engineering features...")
        
        df_engineered = df.copy()
        
        # Create interaction features
        df_engineered = self.create_interaction_features(df_engineered)
        
        # Create binned features
        df_engineered = self.create_binned_features(df_engineered)
        
        print(f"Original features: {len(df.columns)}")
        print(f"Engineered features: {len(df_engineered.columns)}")
        
        return df_engineered
