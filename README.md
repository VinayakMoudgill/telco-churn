# Telco Customer Churn Prediction

Predict whether a telecom customer will leave (churn), using machine learning.

**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns, 26.5% churn.

## Project structure
```
telco-churn/
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset
├── churn_analysis.ipynb    # full analysis: EDA, training, evaluation, insights
├── train.py                # script version: trains and saves the best model
├── app.py                  # Streamlit web app for live predictions
├── run.sh                  # one-command launcher: setup + train + start app
├── models/churn_model.joblib
├── reports/                # metrics.json, ROC curves, confusion matrix, comparison chart
└── requirements.txt
```

## How to run

### Quick start (one command)
```bash
./run.sh
```
`run.sh` does everything in one step:
1. Creates a `.venv` virtual environment and installs `requirements.txt` (only if `.venv` doesn't already exist)
2. Trains the models with `train.py` and saves `models/churn_model.joblib` (only if no model is saved yet; use `./run.sh --retrain` to force it)
3. Starts the Streamlit app and prints the link, http://localhost:8501 by default (if that port is busy it uses the next free one)

Stop the app with **Ctrl+C**. To choose the port, run `PORT=8600 ./run.sh`. Any other arguments are passed to Streamlit.

The script works from any folder, so you can call it by its full path:
```bash
/path/to/telco-churn/run.sh
```
or make it a command you can type anywhere:
```bash
mkdir -p ~/.local/bin && ln -sf "$(pwd)/run.sh" ~/.local/bin/churn   # run once, from the project folder
churn
```

### Manual steps
```bash
pip install -r requirements.txt
python train.py               # trains the models and saves models/churn_model.joblib
streamlit run app.py          # opens the app at http://localhost:8501
jupyter notebook churn_analysis.ipynb
```
> Run `python train.py` once on your machine before starting the app, so the saved model matches your scikit-learn version.

## Approach
1. **Cleaning:** convert `TotalCharges` to numeric (11 blanks → 0), drop `customerID`, encode the target.
2. **EDA:** churn rate by every feature, distributions, correlations.
3. **Preprocessing:** `StandardScaler` for numeric columns and `OneHotEncoder` for categorical ones, inside a sklearn `Pipeline`.
4. **Models:** Logistic Regression, Random Forest, XGBoost, each with class-imbalance handling.
5. **Selection:** 5-fold stratified cross-validation ROC-AUC, then a final check on a 20% held-out test set.

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| **Random Forest (best)** | **0.760** | **0.533** | **0.786** | **0.635** | **0.842** |
| XGBoost | 0.754 | 0.525 | 0.765 | 0.622 | 0.842 |

The best model catches about **79% of customers who actually churn**.

## Key insights
- **Contract:** month-to-month 42.7% churn vs one-year 11.3% vs two-year 2.8%
- **Internet:** fiber optic 41.9% churn vs DSL 19.0%
- **Payment:** electronic check 45.3% churn, the highest of any method
- **Tenure:** most churners leave in their first months
- **Gender:** almost no effect (26.9% vs 26.2%)

## Future work
Hyperparameter tuning (GridSearchCV), decision-threshold tuning, SHAP explainability, deploying the app on Streamlit Cloud.
