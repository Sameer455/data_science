# Customer Churn Prediction - End-to-End Data Science Project

A comprehensive end-to-end data science project for predicting customer churn in a telecommunications company.

## Project Overview

This project demonstrates a complete data science pipeline from data loading to model deployment, including:
- Data generation and loading
- Exploratory Data Analysis (EDA)
- Data preprocessing and cleaning
- Feature engineering
- Model training and evaluation
- Hyperparameter tuning
- Visualization and reporting

## Project Structure

```
data_science/
├── data/                 # Data files
│   └── churn_data.csv   # Dataset (auto-generated)
├── src/                  # Source code
│   ├── config.py        # Configuration settings
│   ├── data_loader.py   # Data loading and generation
│   ├── data_preprocessing.py  # Data cleaning and preprocessing
│   ├── feature_engineering.py # Feature engineering
│   ├── model_training.py      # Model training and evaluation
│   ├── visualization.py       # Visualization functions
│   └── main.py               # Main pipeline script
├── models/              # Trained models
├── notebooks/           # Jupyter notebooks for exploration
├── results/             # Results and visualizations
│   ├── *.png           # Generated plots
│   └── model_results.csv # Model comparison results
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete pipeline:

```bash
python src/main.py
```

This will:
1. Generate sample customer churn data (if not present)
2. Perform data preprocessing
3. Engineer features
4. Train multiple machine learning models
5. Evaluate and compare models
6. Generate visualizations
7. Save the best model

### Individual Components

You can also use individual modules:

#### Load Data
```python
from src.data_loader import load_data

df = load_data()
```

#### Preprocess Data
```python
from src.data_preprocessing import DataPreprocessor
from src.config import CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL

preprocessor = DataPreprocessor()
X, y = preprocessor.prepare_features(
    df, CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL
)
```

#### Train Models
```python
from src.model_training import ModelTrainer

trainer = ModelTrainer()
trainer.initialize_models()
results_df, best_model = trainer.train_models(X_train, y_train, X_test, y_test)
```

## Models Used

The project compares multiple machine learning algorithms:
- **Logistic Regression**: Baseline linear model
- **Random Forest**: Ensemble tree-based model
- **Gradient Boosting**: Advanced boosting algorithm
- **Support Vector Machine (SVM)**: Kernel-based model

## Features

### Data Features
- Customer demographics (gender, age)
- Service information (phone, internet, streaming services)
- Contract details (type, billing method)
- Usage metrics (tenure, monthly charges, total charges)

### Engineered Features
- High value customer indicator
- Average monthly value
- Number of services
- Tenure groups
- Monthly charges groups

## Evaluation Metrics

The project evaluates models using:
- **Accuracy**: Overall correctness
- **Precision**: True positive rate among predictions
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

## Results

Results are saved in the `results/` directory:
- Model comparison CSV file
- Data distribution plots
- Correlation heatmap
- Feature importance plots
- Confusion matrices
- ROC curves

## Customization

### Modify Configuration

Edit `src/config.py` to:
- Change data paths
- Adjust model parameters
- Modify feature lists
- Update train/test split ratio

### Add New Models

Add new models in `src/model_training.py`:

```python
self.models['Your Model'] = YourModelClass(
    parameters=values
)
```

### Add New Features

Extend `src/feature_engineering.py` to create custom features.

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Plotting library
- **seaborn**: Statistical visualization
- **joblib**: Model serialization

## Project Highlights

✅ Complete end-to-end pipeline
✅ Multiple model comparison
✅ Hyperparameter tuning
✅ Comprehensive visualizations
✅ Feature engineering
✅ Model persistence
✅ Clean, modular code structure

## Next Steps

Possible enhancements:
- Deploy model as an API (Flask/FastAPI)
- Create a web dashboard (Streamlit/Dash)
- Implement real-time prediction
- Add more sophisticated feature engineering
- Implement model versioning
- Add automated retraining pipeline

## License

This project is for educational purposes.

## Author

Data Science Project - End-to-End Implementation
