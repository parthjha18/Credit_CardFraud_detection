import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, recall_score, roc_curve, roc_auc_score

warnings.filterwarnings('ignore')


# 1. Load Data
def load_data(file_path):
    print("\nLoading dataset...")
    df = pd.read_csv(file_path)
    print(df.head())
    print("\nClass Distribution:")
    print(df['Class'].value_counts())
    return df


# 2. Preprocessing
def preprocess(df):
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df = df.drop(['Time'], axis=1)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    return X, y, scaler


# 3. Split Data
def split_data(X, y):
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )


# 4. Apply SMOTE
def apply_smote(X_train, y_train):
    print("\nApplying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(y_train_sm.value_counts())
    return X_train_sm, y_train_sm


# 5. Cross Validation
def cross_validation(X, y):
    print("\nCross Validation")
    model = LogisticRegression(max_iter=1000)
    scores = cross_val_score(model, X, y, cv=5, scoring='recall')
    print("Recall scores:", np.round(scores, 4))
    print("Average Recall:", scores.mean())


# 6. Train Models
def train_models(X_train, y_train, X_test, y_test):
    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42)
    
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    
    models = {"Logistic Regression": lr, "Random Forest": rf}
    
    for name, model in models.items():
        print(f"\n--- {name} ---")
        y_pred = model.predict(X_test)
        
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        print("Recall:", recall_score(y_test, y_pred))
    
    return models


# 7. Visualization (ROC Curve)
def plot_roc(models, X_test, y_test):
    print("\nShowing ROC Curve...")
    plt.figure()
    
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()


# 8. Real-Time Prediction
def real_time_prediction(model, scaler, feature_columns):
    print("\n--- Real Time Prediction ---")
    
    try:
        amount = float(input("Enter amount (default 100): ") or 100)
    except:
        amount = 100
    
    sample = np.zeros(len(feature_columns))
    sample_df = pd.DataFrame([sample], columns=feature_columns)
    
    sample_df['Amount'] = scaler.transform([[amount]])[0][0]
    sample_df['V1'] = -3.0
    sample_df['V2'] = 4.0
    
    pred = model.predict(sample_df)[0]
    prob = model.predict_proba(sample_df)[0][1]
    
    if pred == 1:
        print(f"FRAUD DETECTED (Confidence: {prob:.2%})")
    else:
        print(f"SAFE TRANSACTION (Risk: {prob:.2%})")


# Main
def main():
    df = load_data("creditcard.csv")
    
    X, y, scaler = preprocess(df)
    
    cross_validation(X, y)
    
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)
    
    models = train_models(X_train_sm, y_train_sm, X_test, y_test)
    
    plot_roc(models, X_test, y_test)
    
    # Use Random Forest for demo
    best_model = models["Random Forest"]
    real_time_prediction(best_model, scaler, X.columns)
    
    import joblib
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("\n[SUCCESS] Saved model.pkl and scaler.pkl for Flask API.")


if __name__ == "__main__":
    main()