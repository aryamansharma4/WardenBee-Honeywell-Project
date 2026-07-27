import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union

class AttackClassifier:
    """
    Anomaly Classification Layer - Maps flagged anomalies to specific 
    Honeywell Cyber Threat Taxonomy categories based on feature vectors 
    and SHAP attribution signatures.
    """
    ATTACK_CATEGORIES = [
        "Brute Force",
        "Impossible Travel",
        "Credential Stuffing",
        "Lateral Movement",
        "Device Spoofing",
        "Low-and-Slow Exfiltration"
    ]

    def __init__(self) -> None:
        pass

    def classify_anomaly(
        self, 
        event_data: pd.Series, 
        feature_attributions: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Classifies an anomalous event into its primary attack taxonomy category
        and provides confidence scores per category.
        """
        scores: Dict[str, float] = {cat: 0.05 for cat in self.ATTACK_CATEGORIES}
        
        cmd_seq = str(event_data.get("command_sequence", ""))
        session_dur = float(event_data.get("session_duration", 0.0))
        auth_method = str(event_data.get("auth_method", ""))
        resource = str(event_data.get("resource_accessed", ""))
        source_ip = str(event_data.get("source_ip", ""))
        device_fp = str(event_data.get("device_fingerprint", ""))
        
        # 1. Brute Force Signature: Rapid auth, password attempts, privilege escalation commands
        if "escalate_priv" in cmd_seq or (auth_method == "PASSWORD" and session_dur < 10.0 and cmd_seq.count("login") > 2):
            scores["Brute Force"] += 0.85
        elif feature_attributions.get("cmd_risk_score", 0) > 0.2 and auth_method == "PASSWORD":
            scores["Brute Force"] += 0.45

        # 2. Impossible Travel Signature: External IP jumps, high IP octet attributions
        if source_ip.startswith("185.220.") or (feature_attributions.get("ip_octet1", 0) > 0.35):
            scores["Impossible Travel"] += 0.90

        # 3. Credential Stuffing Signature: Known proxy IP, rapid login/logout sequences
        if source_ip == "194.26.29.112" or ("login;logout" in cmd_seq and auth_method == "PASSWORD"):
            scores["Credential Stuffing"] += 0.88

        # 4. Lateral Movement Signature: Accessing DOMAIN_CONTROLLER / high privilege resources + network scans
        if resource in ["DOMAIN_CONTROLLER", "S3_BACKUP"] and ("network_scan" in cmd_seq or session_dur > 1000.0):
            scores["Lateral Movement"] += 0.85
        elif feature_attributions.get("resource_code", 0) > 0.25 and "scan" in cmd_seq:
            scores["Lateral Movement"] += 0.50

        # 5. Device Spoofing Signature: Spoofed device FP, device novelty feature attribution
        if "SPOOFED_DEV" in device_fp or feature_attributions.get("device_novelty", 0) > 0.25:
            scores["Device Spoofing"] += 0.82

        # 6. Low-and-Slow Exfiltration Signature: Exfil/dump commands, off-hours, long sessions
        if "dump_db" in cmd_seq or "exfil_data" in cmd_seq or (session_dur > 3000.0 and resource == "CUSTOMER_DATA"):
            scores["Low-and-Slow Exfiltration"] += 0.92

        # Normalize confidence scores
        max_cat = max(scores, key=scores.get)
        total_score = sum(scores.values())
        confidences = {k: round(v / total_score, 3) for k, v in scores.items()}

        return {
            "primary_attack_category": max_cat,
            "confidence_score": round(confidences[max_cat], 2),
            "category_breakdown": confidences
        }
