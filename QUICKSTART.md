# Quick Start Guide

Get started with the Customer Churn Prediction project in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Run the Complete Pipeline

```bash
python src/main.py
```

This will:
- Generate sample customer churn data (if not present)
- Perform data preprocessing
- Engineer features
- Train multiple machine learning models
- Evaluate and compare models
- Generate visualizations
- Save the best model

## Step 3: View Results

After running the pipeline, check:
- **Models**: Saved in `models/` directory
- **Visualizations**: Saved in `results/` directory
- **Results CSV**: `results/model_results.csv`

## Step 4: Make Predictions (Optional)

After training the model, you can make predictions on new data:

```python
from src.predict import predict_churn
import pandas as pd

# Create sample customer data
sample_data = pd.DataFrame({
    'customer_id': ['CUST_00001'],
    'gender': ['Male'],
    'tenure': [12],
    'contract': ['Month-to-month'],
    'monthly_charges': [95.50],
    # ... add other required columns
})

results, predictions, probabilities = predict_churn(sample_data)
print(results[['customer_id', 'churn_prediction', 'churn_probability']])
```

## Step 5: Explore with Jupyter Notebook

```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
```

## Project Structure

```
data_science/
├── data/              # Data files
├── src/               # Source code
│   ├── main.py       # Main pipeline (START HERE)
│   ├── predict.py    # Prediction script
│   └── ...
├── models/            # Trained models
├── notebooks/         # Jupyter notebooks
├── results/           # Results and visualizations
└── requirements.txt   # Dependencies
```

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Make sure you're running from the project root directory.

### Issue: Model not found
**Solution**: Run `python src/main.py` first to train the models.

### Issue: Import errors
**Solution**: Ensure all dependencies are installed: `pip install -r requirements.txt`

## Next Steps

1. Customize the configuration in `src/config.py`
2. Add your own data to `data/churn_data.csv`
3. Experiment with different models
4. Modify feature engineering in `src/feature_engineering.py`
5. Explore the Jupyter notebook for deeper analysis

Happy analyzing! 🚀
