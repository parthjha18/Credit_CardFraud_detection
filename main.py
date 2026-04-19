import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score, 
    recall_score, f1_score, roc_auc_score, roc_curve
)

# Suppress sklearn/xgboost warnings for cleaner output
warnings.filterwarnings('ignore')

def data_loading(file_path):
    """Loads the dataset and prints basic initial statistics (Existing Logic)."""
    print("\n" + "="*50)
    print("      CREDIT CARD FRAUD DETECTION PROJECT")
    print("="*50)
    
    print(f"\n[INFO] Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Original Exploratory Logic
    print("\n--- Exploratory Data Analysis ---")
    print(df.head())
    
    print("\nDataset Info:")
    df.info()
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    print("\nClass Distribution:")
    print(df['Class'].value_counts())
    
    print("\n[INFO] Displaying Class Distribution plot (Close window to continue)...")
    sns.countplot(x='Class', data=df)
    plt.title("Class Distribution (0 = Normal, 1 = Fraud)")
    plt.show()
    
    return df

def preprocessing(df):
    """Scales Amount and removes Time (Existing Logic Enhanced)."""
    print("\n[INFO] Preprocessing data...")
    scaler = StandardScaler()
    
    # Scale 'Amount'
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    
    # Drop 'Time'
    df = df.drop(['Time'], axis=1)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y, scaler

def cross_validation_analysis(X, y):
    """Performs Stratified K-Fold CV to assess baseline performance consistently."""
    print("\n" + "-"*50)
    print("6. Cross Validation (Stratified K-Fold on Logistic Regression)")
    print("-"*50)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = LogisticRegression(max_iter=1000)
    scores = cross_val_score(model, X, y, cv=skf, scoring='recall')
    
    print(f"Recall across 5 folds: {np.round(scores, 4)}")
    print(f"Average CV Recall: {scores.mean():.4f}")

def imbalance_handling_comparison(X_train, y_train, X_test, y_test):
    """Trains LR without SMOTE and with SMOTE to show the value of oversampling."""
    print("\n" + "-"*50)
    print("5. Imbalance Handling Comparison")
    print("-"*50)
    
    # Train Logistic Regression WITHOUT SMOTE
    lr_basic = LogisticRegression(max_iter=1000)
    lr_basic.fit(X_train, y_train)
    y_pred_basic = lr_basic.predict(X_test)
    recall_basic = recall_score(y_test, y_pred_basic)
    
    print("\n--- Training WITH SMOTE ---")
    # Train Logistic Regression WITH SMOTE (Existing Logic)
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print("Class distribution after SMOTE:")
    print(y_train_smote.value_counts())
    
    lr_smote = LogisticRegression(max_iter=1000)
    lr_smote.fit(X_train_smote, y_train_smote)
    y_pred_smote = lr_smote.predict(X_test)
    recall_smote = recall_score(y_test, y_pred_smote)
    
    print(f"\nRecall WITHOUT SMOTE : {recall_basic:.4f}")
    print(f"Recall WITH SMOTE    : {recall_smote:.4f}")
    print("=> Observation: SMOTE significantly increases recall, preventing the model from just guessing 'Normal'.")
    
    return X_train_smote, y_train_smote, lr_smote

def train_and_compare_models(X_train_smote, y_train_smote, X_test, y_test, lr_model):
    """Trains Multiple Models and Compares them across key metrics."""
    print("\n" + "-"*50)
    print("1. Model Comparison (Trained on SMOTE Data)")
    print("-"*50)
    
    # Initialize Models (limiting estimators to ensure fast execution for demo)
    rf = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42, n_jobs=-1)
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    
    print("[INFO] Training Random Forest...")
    rf.fit(X_train_smote, y_train_smote)
    
    print("[INFO] Training XGBoost...")
    xgb.fit(X_train_smote, y_train_smote)
    
    models = {
        'Logistic Regression': lr_model,
        'Random Forest': rf,
        'XGBoost': xgb
    }
    
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else np.zeros(len(y_test))
        
        # Original logic requirements: classification report & confusion matrix
        print(f"\n--- {name} Existing Logic Outputs ---")
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))
        
        # Custom Comparison Metrics
        results.append({
            'Model': name,
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        })
        
    comparison_df = pd.DataFrame(results)
    print("\n=> Model Comparison Table:")
    print(comparison_df.to_string(index=False))
    
    best_model_row = comparison_df.sort_values(by=['Recall', 'F1-score'], ascending=False).iloc[0]
    print(f"\n🏆 Best Model (prioritizing Recall/F1): {best_model_row['Model']}")
    
    return models

def threshold_tuning(model, X_test, y_test):
    """Experiments with confidence thresholds to balance False Positives and False Negatives."""
    print("\n" + "-"*50)
    print("2. Threshold Tuning (Logistic Regression)")
    print("-"*50)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = [0.2, 0.3, 0.5, 0.7]
    tuning_res = []
    
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        tuning_res.append({
            'Threshold': t,
            'Precision': precision_score(y_test, y_pred_t),
            'Recall': recall_score(y_test, y_pred_t),
            'F1-score': f1_score(y_test, y_pred_t)
        })
        
    print(pd.DataFrame(tuning_res).to_string(index=False))

def cost_based_analysis(model, X_test, y_test, threshold=0.3):
    """Demonstrates a simple business cost function."""
    print("\n" + "-"*50)
    print("8. Cost-based Analysis (Simulated Business Impact)")
    print("-"*50)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    cost_fn = 1000 # High cost for missing fraud
    cost_fp = 10   # Low cost for false alarms
    
    print(f"Using Model at {threshold} threshold:")
    print(f"False Negatives (Missed Fraud): {fn}  -> Cost: ${fn * cost_fn}")
    print(f"False Positives (False Alarm):  {fp}  -> Cost: ${fp * cost_fp}")
    print(f"Total Projected Cost: ${(fn * cost_fn) + (fp * cost_fp)}")

def plot_results(models_dict, X_test, y_test, feature_columns):
    """Plots ROC curves and Top Feature Importances."""
    print("\n" + "-"*50)
    print("3 & 4. Visualizations: ROC Curve & Feature Importance")
    print("-"*50)
    print("[INFO] Displaying plots (Close window to proceed)...")
    
    # Figure 1: ROC Curves
    plt.figure(figsize=(10, 6))
    for name, model in models_dict.items():
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = roc_auc_score(y_test, y_prob)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})')
            
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid()
    plt.show()

    # Figure 2: Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Logistic Regression Coefs
    lr_model = models_dict['Logistic Regression']
    coefs = pd.Series(lr_model.coef_[0], index=feature_columns).sort_values()
    top_coefs = pd.concat([coefs.head(5), coefs.tail(5)])
    top_coefs.plot(kind='barh', ax=axes[0], color='skyblue')
    axes[0].set_title("LR Coefficients (Top Impactful Features)")
    
    # Random Forest Importance
    rf_model = models_dict['Random Forest']
    importances = pd.Series(rf_model.feature_importances_, index=feature_columns).sort_values(ascending=False).head(10)
    importances.sort_values().plot(kind='barh', ax=axes[1], color='lightgreen')
    axes[1].set_title("Random Forest Feature Importance (Top 10)")
    
    plt.tight_layout()
    plt.show()

def real_time_prediction_simulation(model, scaler, feature_columns):
    """A CLI function simulating real-time fraud checks."""
    print("\n" + "-"*50)
    print("7. Real-Time Prediction Simulation")
    print("-"*50)
    print("Input mock transaction data to test the model (press Enter for defaults).")
    
    try:
        amt_str = input("Enter Transaction Amount (e.g. 500) [Default=100.0]: ")
        amount = float(amt_str) if amt_str else 100.0
        
        v1_str = input("Enter standard V1 component (e.g. -2.3) [Default=-3.5]: ")
        v1 = float(v1_str) if v1_str else -3.5
    except ValueError:
        print("[WARNING] Invalid input detected. Using completely default risky values.")
        amount = 1000.0
        v1 = -5.0

    # Build a silent array filling the remaining PCA components with 0
    sample_data = np.zeros(len(feature_columns))
    sample_df = pd.DataFrame([sample_data], columns=feature_columns)
    
    # Inject inputs
    scaled_amount = scaler.transform([[amount]])[0][0]
    sample_df['Amount'] = scaled_amount
    sample_df['V1'] = v1
    # Adding a risky V2 and V3 for better demonstration if user uses defaults
    sample_df['V2'] = 4.0
    sample_df['V3'] = -5.0

    pred = model.predict(sample_df)[0]
    prob = model.predict_proba(sample_df)[0][1]
    
    print("\n[  TRANSACTION RESULT  ]")
    if pred == 1:
        print(f"🚨 FRAUD DETECTED! Confidence: {prob:.2%}")
    else:
        print(f"✅ TRANSACTION APPROVED. Fraud Risk: {prob:.2%}")

def final_documentation():
    print("\n" + "="*50)
    print("          10. FINAL PROJECT SUMMARY            ")
    print("="*50)
    print("Q1: Why is Recall prioritized over Precision?")
    print("-> In Fraud Detection, missed fraud (False Negatives) costs thousands of dollars.")
    print("-> False Alarms (False Positives) simply mean calling the customer to verify, which is cheap.")
    print("-> Thus, we maximize Recall to catch as much fraud as possible.\n")
    
    print("Q2: What is the Trade-off between Precision and Recall?")
    print("-> By lowering the probability threshold (e.g., from 0.5 to 0.2), Recall increases.")
    print("-> However, Precision drops as more legitimate transactions get flagged by mistake.\n")
    
    print("Q3: Why was SMOTE used?")
    print("-> Fraud comprises ~0.17% of all data. Without SMOTE, the model ignores the minority class")
    print("-> and guesses 'Normal' every time for fake high accuracy.")
    print("-> SMOTE synthesized new fraud cases during training, allowing models to learn actual fraud patterns.")
    print("="*50 + "\n")

def main():
    # Load and prep
    df = data_loading("creditcard.csv")
    X, y, scaler = preprocessing(df)
    
    # Splitting Data (Existing Logic)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nData split complete: Train rows={X_train.shape[0]}, Test rows={X_test.shape[0]}")
    
    # 5. Handle Imbalance (SMOTE Comparison)
    X_train_smote, y_train_smote, lr_smote = imbalance_handling_comparison(X_train, y_train, X_test, y_test)
    
    # 6. Cross Validation
    cross_validation_analysis(X_train, y_train)
    
    # 1. Model Comparison
    models_dict = train_and_compare_models(X_train_smote, y_train_smote, X_test, y_test, lr_smote)
    
    # 2. Threshold Tuning
    threshold_tuning(lr_smote, X_test, y_test)
    
    # 8. Cost Analysis
    cost_based_analysis(lr_smote, X_test, y_test, threshold=0.3)
    
    # 3 & 4. Visualizations
    plot_results(models_dict, X_test, y_test, X.columns)
    
    # 7. Real Time Simulation
    # Passing the Random Forest as the strongest model typically to demonstration
    best_demo_model = models_dict['Random Forest']
    real_time_prediction_simulation(best_demo_model, scaler, X.columns)
    
    # 10. Documentation
    final_documentation()

if __name__ == "__main__":
    main()