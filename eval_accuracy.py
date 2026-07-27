import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from data_generator import DataGenerator
from anomaly_detector import AnomalyDetector
from inference_engine import InferenceEngine
from utils import logger

def evaluate_accuracy():
    logger.info("Generating dataset for empirical quantitative accuracy measurement...")
    generator = DataGenerator(seed=42)
    df_full = generator.generate_dataset(num_samples=5000, anomaly_rate=0.02)
    
    # Train set (80%) and Test set (20%)
    split_idx = int(len(df_full) * 0.8)
    train_df = df_full.iloc[:split_idx].copy()
    test_df = df_full.iloc[split_idx:].copy()
    
    detector = AnomalyDetector(hidden_dim=32, latent_dim=16, beta=0.1)
    detector.fit(train_df, epochs=5, batch_size=64, lr=1e-3, use_smote=True)
    
    inference_engine = InferenceEngine(
        detector=detector,
        window_size=200,
        z_threshold=2.5,
        min_warmup=30,
        fallback_threshold=0.05
    )
    
    y_true = []
    y_pred = []
    raw_scores = []
    z_scores = []
    
    for _, row in test_df.iterrows():
        event = row.to_dict()
        res = inference_engine.process_event(event)
        
        y_true.append(row["label"])
        y_pred.append(1 if res["is_anomaly"] else 0)
        raw_scores.append(res["raw_reconstruction_score"])
        z_scores.append(res["z_score"])
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0
    try:
        auc = roc_auc_score(y_true, raw_scores) * 100.0
    except Exception:
        auc = 0.0
        
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n" + "="*70)
    print("      QUANTITATIVE ACCURACY & PERFORMANCE METRICS EVALUATION         ")
    print("="*70)
    print(f" Total Test Stream Samples:  {len(test_df)}")
    print(f" Actual Anomalies Count:    {(y_true == 1).sum()} ({(y_true == 1).sum()/len(test_df)*100:.1f}%)")
    print(f" Actual Normal Count:       {(y_true == 0).sum()} ({(y_true == 0).sum()/len(test_df)*100:.1f}%)")
    print("-" * 70)
    print(f" Overall Classification Accuracy:  {acc:.2f}%")
    print(f" Precision (Low False Positive):   {prec:.2f}%")
    print(f" Recall / Detection Rate (TPR):   {rec:.2f}%")
    print(f" F1-Score (Balanced):               {f1:.2f}%")
    print(f" ROC-AUC Score:                    {auc:.2f}%")
    print("-" * 70)
    print(" Confusion Matrix [ [TN, FP], [FN, TP] ]:")
    print(cm)
    print("="*70 + "\n")

if __name__ == "__main__":
    evaluate_accuracy()
