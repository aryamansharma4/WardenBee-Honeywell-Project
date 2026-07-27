import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any, Union, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BehavioralAnomalyDetection")

# Canonical Enums / Schemas
ENTITY_TYPES = ["USER", "ADMIN", "SERVICE_ACCOUNT"]
AUTH_METHODS = ["PASSWORD", "MFA", "API_KEY", "CERTIFICATE"]
RESOURCES = [
    "HR_PORTAL", "PAYROLL_DB", "CUSTOMER_DATA", "SOURCE_CODE", 
    "AUTH_SERVER", "S3_BACKUP", "DOMAIN_CONTROLLER", "REST_API"
]
COMMAND_VOCAB = [
    "login", "logout", "read_file", "write_file", "delete_file", 
    "execute_script", "dump_db", "escalate_priv", "network_scan", "exfil_data"
]

class FeaturePreprocessor:
    """
    Encoder and scaling utility for converting tabular/sequence log entries
    into normalized dense vectors suited for VAE-GRU deep learning models.
    """
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.entity_type_encoder = LabelEncoder()
        self.auth_method_encoder = LabelEncoder()
        self.resource_encoder = LabelEncoder()
        
        self.entity_type_encoder.fit(ENTITY_TYPES)
        self.auth_method_encoder.fit(AUTH_METHODS)
        self.resource_encoder.fit(RESOURCES)
        self.is_fitted = False
        
        # Feature names used for SHAP attribution
        self.feature_names: List[str] = [
            "entity_type_code",
            "ip_octet1",
            "ip_octet4",
            "resource_code",
            "auth_method_code",
            "session_duration",
            "command_count",
            "cmd_risk_score",
            "device_novelty",
            "hour_of_day"
        ]

    def _extract_ip_features(self, ip_str: str) -> Tuple[float, float]:
        try:
            parts = [int(p) for p in str(ip_str).split(".")]
            if len(parts) == 4:
                return float(parts[0]), float(parts[3])
        except Exception:
            pass
        return 0.0, 0.0

    def _compute_command_risk(self, cmd_seq: Union[List[str], str]) -> Tuple[float, float]:
        if isinstance(cmd_seq, str):
            cmds = cmd_seq.split(";")
        elif isinstance(cmd_seq, list):
            cmds = cmd_seq
        else:
            cmds = []
            
        high_risk_cmds = {"dump_db", "escalate_priv", "network_scan", "exfil_data"}
        risk_score = sum(2.5 if c in high_risk_cmds else 0.5 for c in cmds)
        return float(len(cmds)), float(risk_score)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        features = self._extract_raw_features(df)
        scaled_features = self.scaler.fit_transform(features)
        self.is_fitted = True
        return scaled_features

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeaturePreprocessor must be fitted before transform.")
        features = self._extract_raw_features(df)
        return self.scaler.transform(features)

    def _extract_raw_features(self, df: pd.DataFrame) -> np.ndarray:
        raw_list = []
        for _, row in df.iterrows():
            e_type = str(row.get("entity_type", "USER"))
            e_code = self.entity_type_encoder.transform([e_type])[0] if e_type in ENTITY_TYPES else 0

            ip_o1, ip_o4 = self._extract_ip_features(str(row.get("source_ip", "127.0.0.1")))

            res = str(row.get("resource_accessed", "HR_PORTAL"))
            res_code = self.resource_encoder.transform([res])[0] if res in RESOURCES else 0

            auth = str(row.get("auth_method", "PASSWORD"))
            auth_code = self.auth_method_encoder.transform([auth])[0] if auth in AUTH_METHODS else 0

            dur = float(row.get("session_duration", 0.0))

            cmd_count, cmd_risk = self._compute_command_risk(row.get("command_sequence", []))

            device_fp = str(row.get("device_fingerprint", "dev_default"))
            device_novelty = float(hash(device_fp) % 100) / 100.0

            try:
                ts = pd.to_datetime(row.get("timestamp", 0), unit="s" if isinstance(row.get("timestamp"), (int, float)) else None)
                hour = float(ts.hour)
            except Exception:
                hour = 12.0

            vec = [
                float(e_code),
                float(ip_o1),
                float(ip_o4),
                float(res_code),
                float(auth_code),
                dur,
                cmd_count,
                cmd_risk,
                device_novelty,
                hour
            ]
            raw_list.append(vec)

        return np.array(raw_list, dtype=np.float32)
