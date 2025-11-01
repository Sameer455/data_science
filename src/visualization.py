"""
Visualization module
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix
import os
from config import RESULTS_DIR

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class Visualizer:
    """Handles all visualizations"""
    
    def __init__(self):
        os.makedirs(RESULTS_DIR, exist_ok=True)
    
    def plot_data_distribution(self, df, save=True):
        """Plot target variable distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Churn distribution
        churn_counts = df['churn'].value_counts()
        axes[0, 0].pie(churn_counts.values, labels=churn_counts.index, 
                      autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Churn Distribution')
        
        # Churn by contract
        if 'contract' in df.columns:
            sns.countplot(data=df, x='contract', hue='churn', ax=axes[0, 1])
            axes[0, 1].set_title('Churn by Contract Type')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Churn by tenure
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(df['tenure'], bins=5)
            sns.countplot(data=df, x='tenure_group', hue='churn', ax=axes[1, 0])
            axes[1, 0].set_title('Churn by Tenure Group')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Monthly charges distribution
        if 'monthly_charges' in df.columns:
            sns.histplot(data=df, x='monthly_charges', hue='churn', 
                        kde=True, ax=axes[1, 1])
            axes[1, 1].set_title('Monthly Charges Distribution by Churn')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(RESULTS_DIR, 'data_distribution.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"Distribution plot saved to {RESULTS_DIR}")
        
        return fig
    
    def plot_correlation_heatmap(self, df, save=True):
        """Plot correlation heatmap"""
        # Select numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_cols) > 1:
            fig, ax = plt.subplots(figsize=(12, 10))
            correlation_matrix = df[numerical_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, fmt='.2f', 
                       cmap='coolwarm', center=0, ax=ax,
                       square=True, linewidths=1)
            ax.set_title('Correlation Heatmap')
            plt.tight_layout()
            
            if save:
                plt.savefig(os.path.join(RESULTS_DIR, 'correlation_heatmap.png'), 
                           dpi=300, bbox_inches='tight')
                print(f"Correlation heatmap saved to {RESULTS_DIR}")
            
            return fig
    
    def plot_feature_importance(self, model, feature_names, save=True):
        """Plot feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.barh(range(len(indices[:20])), importances[indices[:20]])
            ax.set_yticks(range(len(indices[:20])))
            ax.set_yticklabels([feature_names[i] for i in indices[:20]])
            ax.set_xlabel('Feature Importance')
            ax.set_title('Top 20 Feature Importance')
            plt.tight_layout()
            
            if save:
                plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'), 
                           dpi=300, bbox_inches='tight')
                print(f"Feature importance plot saved to {RESULTS_DIR}")
            
            return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name="Model", save=True):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        ax.set_title(f'Confusion Matrix - {model_name}')
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(RESULTS_DIR, 
                       f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'), 
                       dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_name="Model", save=True):
        """Plot ROC curve"""
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {np.trapz(tpr, fpr):.3f})')
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {model_name}')
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(RESULTS_DIR, 
                       f'roc_curve_{model_name.lower().replace(" ", "_")}.png'), 
                       dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_model_comparison(self, results_df, save=True):
        """Plot model comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            results_df.plot(x='Model', y=metric, kind='barh', ax=ax, legend=False)
            ax.set_title(f'{metric} Comparison')
            ax.set_xlabel(metric)
            ax.grid(True, axis='x')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"Model comparison plot saved to {RESULTS_DIR}")
        
        return fig
