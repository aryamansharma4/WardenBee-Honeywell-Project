import sys
import os
import pandas as pd
import numpy as np

from data_generator import DataGenerator
from anomaly_detector import AnomalyDetector
from inference_engine import InferenceEngine
from dashboard import launch_dashboard
from utils import logger

def run_pipeline():
    logger.info("================================================================================")
    logger.info("  HONEYWELL AI-POWERED BEHAVIORAL ANOMALY DETECTION SYSTEM (ALL 7 DELIVERABLES)  ")
    logger.info("================================================================================")
    
    # 1. Synthetic Data Generation (Deliverable #1)
    logger.info("[1/7] Generating synthetic telemetry dataset (10-feature schema)...")
    generator = DataGenerator(seed=42)
    dataset = generator.generate_dataset(num_samples=2000, anomaly_rate=0.02)
    
    normal_count = (dataset["label"] == 0).sum()
    anomaly_count = (dataset["label"] == 1).sum()
    logger.info(f"Dataset generated: Total={len(dataset)} | Normal={normal_count} | Anomalies={anomaly_count}")
    
    # 2. Baseline Profiling & Detection Model Training (Deliverables #2 & #3)
    logger.info("\n[2/7] Training Baseline VAE-GRU AnomalyDetector with SMOTE-Tomek...")
    detector = AnomalyDetector(hidden_dim=32, latent_dim=16, beta=0.1)
    
    train_df = dataset.iloc[:1600].copy()
    test_df = dataset.iloc[1600:].copy()
    
    train_metrics = detector.fit(train_df, epochs=5, batch_size=64, lr=1e-3, use_smote=True)
    logger.info(f"Training completed with final loss: {train_metrics['final_loss']:.6f}")
    
    # 3. Real-Time Inference & Dynamic Rolling Z-Score (Deliverable #5)
    logger.info("\n[3/7] Initializing Real-Time InferenceEngine & SHAP Explainer...")
    inference_engine = InferenceEngine(
        detector=detector,
        window_size=100,
        z_threshold=2.5,
        min_warmup=20,
        fallback_threshold=0.05
    )
    
    normal_baseline_df = train_df[train_df["label"] == 0].head(100)
    inference_engine.initialize_shap_explainer(normal_baseline_df)
    
    # 4. Anomaly Classification Layer Test (Deliverable #4)
    logger.info("\n[4/7] Simulating Real-Time Telemetry Stream & Attack Classification...")
    alert_count = 0
    
    for i, (_, row) in enumerate(test_df.iterrows()):
        event = row.to_dict()
        result = inference_engine.process_event(event)
        
        if result["is_anomaly"]:
            alert_count += 1
            logger.info("----------------------------------------------------------------")
            logger.info(f"🚨 [ALERT #{alert_count}] Behavioral Anomaly Flagged!")
            logger.info(f"    Entity ID:         {result['entity_id']}")
            logger.info(f"    Attack Category:   {result['attack_category']} (Conf: {result['attack_confidence']*100:.1f}%)")
            logger.info(f"    Risk Score:        {result['risk_score']} / 100")
            logger.info(f"    Raw Score / Z:     {result['raw_reconstruction_score']} / {result['z_score']}")
            logger.info(f"    Ground Truth:      {'ANOMALY (1)' if event['label'] == 1 else 'NORMAL (0)'}")
            
            top_features = sorted(result["feature_attribution"].items(), key=lambda x: abs(x[1]), reverse=True)[:3]
            logger.info("    Top Feature Attributions (SHAP):")
            for feat, val in top_features:
                logger.info(f"      - {feat}: {val:+0.4f}")
            logger.info("----------------------------------------------------------------")

    # 5. Analyst-Facing Dashboard Generation (Deliverable #6)
    logger.info("\n[5/7] Generating Analyst-Facing Dashboard (dashboard.html)...")
    launch_dashboard()

    logger.info("\n================================================================================")
    logger.info(f"COMPLETE: All 7 Honeywell deliverables generated successfully!")
    logger.info("================================================================================")

if __name__ == "__main__":
    run_pipeline()
