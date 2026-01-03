import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
import xgboost as xgb
import lightgbm as lgb
import joblib
import os

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    X = df.drop(['id', 'Class'], axis=1)
    y = df['Class']
    
    # Scaling Amount
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y), scaler

def train_xgboost(X_train, y_train):
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print(f"--- {model_name} Evaluation ---")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    
    return roc_auc, pr_auc

if __name__ == "__main__":
    data_path = 'credit_card_fraud_detection/data/creditcard_2023.csv'
    (X_train, X_test, y_train, y_test), scaler = load_and_preprocess(data_path)
    
    # Train XGBoost
    xgb_model = train_xgboost(X_train, y_train)
    evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    
    # Save models
    os.makedirs('credit_card_fraud_detection/models', exist_ok=True)
    joblib.dump(xgb_model, 'credit_card_fraud_detection/models/xgb_model.pkl')
    joblib.dump(scaler, 'credit_card_fraud_detection/models/scaler.pkl')
    print("Models saved successfully.")
