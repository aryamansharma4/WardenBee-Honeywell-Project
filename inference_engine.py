import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union, Optional, Tuple
from collections import deque

from anomaly_detector import AnomalyDetector
from attack_classifier import AttackClassifier
from utils import logger

try:
    import torch
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

class InferenceEngine:
    """
    Real-time behavioral anomaly detection inference engine.
    Supports continuous stream evaluation, dynamic rolling Z-score 
    thresholding (concept drift adaptation & cold-start mitigation),
    normalized 0-100 risk scoring, SHAP feature attribution,
    and Attack Taxonomy Classification.
    """
    def __init__(
        self,
        detector: AnomalyDetector,
        window_size: int = 200,
        z_threshold: float = 3.0,
        min_warmup: int = 30,
        fallback_threshold: float = 0.05
    ) -> None:
        self.detector = detector
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.min_warmup = min_warmup
        self.fallback_threshold = fallback_threshold
        
        self.score_buffer: deque = deque(maxlen=window_size)
        self.background_features: Optional[np.ndarray] = None
        self.explainer = None
        self.attack_classifier = AttackClassifier()

    def initialize_shap_explainer(self, background_df: pd.DataFrame) -> None:
        """Initializes SHAP explainer on background baseline traffic."""
        X_bg = self.detector.preprocessor.transform(background_df)
        self.background_features = X_bg[:50]
        
        if HAS_SHAP and HAS_TORCH and self.detector.device != "numpy":
            def model_predict_func(x_numpy: np.ndarray) -> np.ndarray:
                self.detector.model.eval()
                x_tens = torch.tensor(x_numpy, dtype=torch.float32).unsqueeze(1).to(self.detector.device)
                with torch.no_grad():
                    recon, _, _ = self.detector.model(x_tens)
                    errs = torch.mean((recon - x_tens) ** 2, dim=(1, 2)).cpu().numpy()
                return errs

            try:
                self.explainer = shap.KernelExplainer(model_predict_func, self.background_features)
                logger.info("SHAP KernelExplainer initialized successfully.")
            except Exception as e:
                logger.warning(f"Could not initialize SHAP KernelExplainer: {e}")

    def compute_z_score(self, raw_score: float) -> Tuple[float, bool]:
        """
        Calculates dynamic Z-score against rolling window statistics.
        Handles Cold-Start using fallback fixed baseline threshold.
        """
        if len(self.score_buffer) < self.min_warmup:
            is_anomaly = raw_score > self.fallback_threshold
            z_score = (raw_score - self.fallback_threshold) / (self.fallback_threshold * 0.5 + 1e-6)
        else:
            mean = np.mean(self.score_buffer)
            std = np.std(self.score_buffer) + 1e-6
            z_score = (raw_score - mean) / std
            is_anomaly = z_score > self.z_threshold
            
        self.score_buffer.append(raw_score)
        return float(z_score), bool(is_anomaly)

    def calculate_risk_score(self, z_score: float) -> float:
        """Maps Z-score to continuous 0-100 risk score scale."""
        risk = min(100.0, max(0.0, z_score * 20.0 + 20.0))
        return round(risk, 2)

    def explain_flagged_event(self, df_single: pd.DataFrame) -> Dict[str, float]:
        """Calculates SHAP feature attribution scores for a flagged anomaly."""
        feature_names = self.detector.preprocessor.feature_names
        X_event = self.detector.preprocessor.transform(df_single)
        
        if HAS_SHAP and self.explainer is not None:
            try:
                shap_vals = self.explainer.shap_values(X_event, nsamples=40)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[0]
                contributions = dict(zip(feature_names, [round(float(v), 4) for v in shap_vals[0]]))
                return contributions
            except Exception as e:
                logger.warning(f"SHAP calculation error: {e}")
                
        if self.background_features is not None:
            bg_mean = np.mean(self.background_features, axis=0)
            devs = np.abs(X_event[0] - bg_mean)
            devs_norm = devs / (np.sum(devs) + 1e-6)
            return dict(zip(feature_names, [round(float(v), 4) for v in devs_norm]))
            
        return {fn: 0.1 for fn in feature_names}

    def process_event(self, event_data: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """
        Accepts a single live telemetry event dictionary or row DataFrame,
        predicts anomaly score, applies rolling Z-score thresholding, 
        assigns risk score, computes SHAP feature attributions,
        and classifies anomaly into specific Honeywell attack taxonomy category.
        """
        if isinstance(event_data, dict):
            df_event = pd.DataFrame([event_data])
        else:
            df_event = event_data.copy()
            
        raw_score = float(self.detector.predict_score(df_event)[0])
        z_score, is_anomaly = self.compute_z_score(raw_score)
        risk_score = self.calculate_risk_score(z_score)
        
        feature_attribution = {}
        attack_classification = {"primary_attack_category": "BENIGN", "confidence_score": 1.0}
        
        if is_anomaly:
            feature_attribution = self.explain_flagged_event(df_event)
            attack_classification = self.attack_classifier.classify_anomaly(df_event.iloc[0], feature_attribution)
            
        entity_id = df_event.iloc[0].get("entity_id", "UNKNOWN")
        timestamp = df_event.iloc[0].get("timestamp", 0)
        
        result = {
            "entity_id": entity_id,
            "timestamp": timestamp,
            "is_anomaly": is_anomaly,
            "raw_reconstruction_score": round(raw_score, 6),
            "z_score": round(z_score, 3),
            "risk_score": risk_score,
            "status": "ALERT" if is_anomaly else "OK",
            "attack_category": attack_classification["primary_attack_category"],
            "attack_confidence": attack_classification["confidence_score"],
            "feature_attribution": feature_attribution,
            "raw_event": df_event.iloc[0].to_dict()
        }
        return result
