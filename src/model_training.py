"""
Model training and evaluation module
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
from config import MODELS_DIR, RANDOM_STATE, CV_FOLDS

class ModelTrainer:
    """Handles model training and evaluation"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def initialize_models(self):
        """Initialize multiple models"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=RANDOM_STATE, max_iter=1000
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, random_state=RANDOM_STATE
            ),
            'SVM': SVC(
                probability=True, random_state=RANDOM_STATE, kernel='rbf'
            )
        }
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train all models and evaluate"""
        print("\n" + "="*60)
        print("Training Models")
        print("="*60)
        
        results = []
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc
            })
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            if roc_auc:
                print(f"ROC-AUC: {roc_auc:.4f}")
        
        results_df = pd.DataFrame(results)
        print("\n" + "="*60)
        print("Model Comparison")
        print("="*60)
        print(results_df.to_string(index=False))
        
        # Select best model based on F1-score
        best_idx = results_df['F1-Score'].idxmax()
        self.best_model_name = results_df.loc[best_idx, 'Model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"\nBest Model: {self.best_model_name} (F1-Score: {results_df.loc[best_idx, 'F1-Score']:.4f})")
        
        return results_df, self.best_model
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='Random Forest'):
        """Perform hyperparameter tuning"""
        print(f"\nPerforming hyperparameter tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
            base_model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        
        elif model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            base_model = GradientBoostingClassifier(random_state=RANDOM_STATE)
        
        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=CV_FOLDS, 
            scoring='f1', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """Detailed model evaluation"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        print("\n" + "="*60)
        print(f"Detailed Evaluation: {model_name}")
        print("="*60)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
            fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
            metrics['roc_curve'] = (fpr, tpr)
        
        return metrics, y_pred, y_pred_proba
    
    def save_model(self, model, model_name, filename=None):
        """Save trained model"""
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        if filename is None:
            filename = f"{model_name.lower().replace(' ', '_')}.pkl"
        
        filepath = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, filepath)
        print(f"Model saved to {filepath}")
        
        return filepath
    
    def load_model(self, filepath):
        """Load trained model"""
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model
