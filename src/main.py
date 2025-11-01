"""
Main pipeline script for the end-to-end data science project
Customer Churn Prediction
"""
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_data
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer
from visualization import Visualizer
from config import (
    CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL,
    DATA_DIR, RESULTS_DIR, MODELS_DIR
)
import pandas as pd

def main():
    """Main pipeline function"""
    print("="*60)
    print("CUSTOMER CHURN PREDICTION - END TO END PROJECT")
    print("="*60)
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    df = load_data()
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Step 2: Initial visualizations
    print("\n[Step 2] Creating initial visualizations...")
    visualizer = Visualizer()
    visualizer.plot_data_distribution(df)
    visualizer.plot_correlation_heatmap(df)
    
    # Step 3: Feature engineering
    print("\n[Step 3] Feature engineering...")
    feature_engineer = FeatureEngineer()
    df = feature_engineer.engineer_features(df)
    
    # Update categorical columns if new ones were created
    new_categorical = [col for col in df.select_dtypes(include=['object']).columns 
                      if col not in CATEGORICAL_COLS and col != TARGET_COL and col != 'customer_id']
    all_categorical = CATEGORICAL_COLS + new_categorical
    
    # Step 4: Data preprocessing
    print("\n[Step 4] Data preprocessing...")
    preprocessor = DataPreprocessor()
    X, y = preprocessor.prepare_features(
        df, all_categorical, NUMERICAL_COLS, TARGET_COL, fit=True
    )
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test, fit=True)
    
    # Step 5: Model training
    print("\n[Step 5] Model training...")
    trainer = ModelTrainer()
    trainer.initialize_models()
    
    # Train all models
    results_df, best_model = trainer.train_models(
        X_train_scaled, y_train, X_test_scaled, y_test
    )
    
    # Save results
    results_df.to_csv(os.path.join(RESULTS_DIR, 'model_results.csv'), index=False)
    print(f"\nModel results saved to {RESULTS_DIR}/model_results.csv")
    
    # Step 6: Detailed evaluation of best model
    print("\n[Step 6] Detailed evaluation of best model...")
    metrics, y_pred, y_pred_proba = trainer.evaluate_model(
        best_model, X_test_scaled, y_test, trainer.best_model_name
    )
    
    # Step 7: Visualizations
    print("\n[Step 7] Creating visualizations...")
    
    # Model comparison
    visualizer.plot_model_comparison(results_df)
    
    # Confusion matrix
    visualizer.plot_confusion_matrix(
        y_test, y_pred, trainer.best_model_name
    )
    
    # ROC curve
    if y_pred_proba is not None:
        visualizer.plot_roc_curve(
            y_test, y_pred_proba, trainer.best_model_name
        )
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        visualizer.plot_feature_importance(
            best_model, X.columns.tolist()
        )
    
    # Step 8: Save best model
    print("\n[Step 8] Saving best model...")
    trainer.save_model(best_model, trainer.best_model_name)
    
    # Step 9: Optional hyperparameter tuning
    print("\n[Step 9] Hyperparameter tuning (optional)...")
    tuned_model = trainer.hyperparameter_tuning(
        X_train_scaled, y_train, 'Random Forest'
    )
    
    if tuned_model:
        print("\nEvaluating tuned model...")
        tuned_metrics, tuned_pred, tuned_proba = trainer.evaluate_model(
            tuned_model, X_test_scaled, y_test, "Tuned Random Forest"
        )
        
        # Save tuned model
        trainer.save_model(tuned_model, "Tuned Random Forest", "tuned_model.pkl")
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nResults saved in: {RESULTS_DIR}")
    print(f"Models saved in: {MODELS_DIR}")
    print(f"\nBest Model: {trainer.best_model_name}")
    print(f"Best F1-Score: {results_df.loc[results_df['F1-Score'].idxmax(), 'F1-Score']:.4f}")

if __name__ == "__main__":
    main()
