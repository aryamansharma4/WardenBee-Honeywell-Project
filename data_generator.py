import numpy as np
import pandas as pd
import time
import random
from typing import List, Dict, Any, Optional
from utils import ENTITY_TYPES, AUTH_METHODS, RESOURCES, COMMAND_VOCAB, logger

class DataGenerator:
    """
    Synthetic dataset generator for cybersecurity behavioral anomaly detection.
    Generates baseline user/service activity logs and injects specific 
    threat patterns (1-3% anomaly rate) using NumPy and Pandas.
    """
    def __init__(self, seed: Optional[int] = 42) -> None:
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.entity_pool: List[str] = [f"USR_{i:04d}" for i in range(1, 201)] + \
                                      [f"ADM_{i:02d}" for i in range(1, 15)] + \
                                      [f"SVC_{i:03d}" for i in range(1, 35)]
        
        self.device_pool: Dict[str, str] = {
            entity: f"DEV_FP_{hash(entity) % 100000:05d}" for entity in self.entity_pool
        }
        
        self.ip_pool: Dict[str, str] = {
            entity: f"10.0.{random.randint(1, 50)}.{random.randint(1, 254)}" for entity in self.entity_pool
        }

    def generate_normal_traffic(self, num_samples: int = 10000) -> pd.DataFrame:
        """Generates realistic normal baseline telemetry events."""
        records = []
        base_timestamp = int(time.time()) - (num_samples * 10)
        
        for i in range(num_samples):
            entity_id = random.choice(self.entity_pool)
            if entity_id.startswith("ADM"):
                e_type = "ADMIN"
                resources = ["DOMAIN_CONTROLLER", "AUTH_SERVER", "REST_API"]
                auths = ["MFA", "CERTIFICATE"]
            elif entity_id.startswith("SVC"):
                e_type = "SERVICE_ACCOUNT"
                resources = ["PAYROLL_DB", "CUSTOMER_DATA", "REST_API", "S3_BACKUP"]
                auths = ["API_KEY", "CERTIFICATE"]
            else:
                e_type = "USER"
                resources = ["HR_PORTAL", "CUSTOMER_DATA", "REST_API"]
                auths = ["PASSWORD", "MFA"]
                
            timestamp = base_timestamp + (i * 12) + random.randint(0, 5)
            source_ip = self.ip_pool[entity_id]
            resource = random.choice(resources)
            auth_method = random.choice(auths)
            session_dur = round(float(np.random.gamma(shape=2.0, scale=120.0)), 2)
            
            num_cmds = random.randint(1, 5)
            cmds = random.choices(["login", "read_file", "write_file", "logout"], weights=[0.3, 0.4, 0.2, 0.1], k=num_cmds)
            cmd_seq = ";".join(cmds)
            
            device_fp = self.device_pool[entity_id]
            
            records.append({
                "entity_id": entity_id,
                "entity_type": e_type,
                "timestamp": timestamp,
                "source_ip": source_ip,
                "resource_accessed": resource,
                "auth_method": auth_method,
                "session_duration": session_dur,
                "command_sequence": cmd_seq,
                "device_fingerprint": device_fp,
                "label": 0
            })
            
        return pd.DataFrame(records)

    def inject_anomalies(self, df: pd.DataFrame, anomaly_rate: float = 0.02) -> pd.DataFrame:
        """
        Injects 6 cyber-attack anomaly patterns into the dataset:
        1. Brute force
        2. Impossible travel
        3. Credential stuffing
        4. Lateral movement
        5. Device spoofing
        6. Low-and-slow exfiltration
        """
        df = df.copy()
        total_samples = len(df)
        num_anomalies = max(1, int(total_samples * anomaly_rate))
        
        logger.info(f"Injecting {num_anomalies} anomalies ({anomaly_rate*100:.1f}% rate) into {total_samples} samples.")
        
        anomaly_indices = np.random.choice(df.index, size=num_anomalies, replace=False)
        patterns = ["brute_force", "impossible_travel", "credential_stuffing", "lateral_movement", "device_spoofing", "low_and_slow_exfil"]
        
        for idx in anomaly_indices:
            pattern = random.choice(patterns)
            
            if pattern == "brute_force":
                df.loc[idx, "auth_method"] = "PASSWORD"
                df.loc[idx, "command_sequence"] = "login;login;login;login;escalate_priv"
                df.loc[idx, "session_duration"] = 2.5
                
            elif pattern == "impossible_travel":
                df.loc[idx, "source_ip"] = f"185.220.{random.randint(1,254)}.{random.randint(1,254)}"
                df.loc[idx, "session_duration"] = 15.0
                
            elif pattern == "credential_stuffing":
                df.loc[idx, "source_ip"] = "194.26.29.112"
                df.loc[idx, "command_sequence"] = "login;logout;login;logout"
                df.loc[idx, "auth_method"] = "PASSWORD"
                
            elif pattern == "lateral_movement":
                df.loc[idx, "resource_accessed"] = "DOMAIN_CONTROLLER"
                df.loc[idx, "command_sequence"] = "read_file;network_scan;escalate_priv"
                df.loc[idx, "session_duration"] = 1450.0
                
            elif pattern == "device_spoofing":
                df.loc[idx, "device_fingerprint"] = f"SPOOFED_DEV_{random.randint(90000, 99999)}"
                df.loc[idx, "auth_method"] = "PASSWORD"
                
            elif pattern == "low_and_slow_exfil":
                df.loc[idx, "resource_accessed"] = "CUSTOMER_DATA"
                df.loc[idx, "command_sequence"] = "dump_db;exfil_data"
                df.loc[idx, "session_duration"] = 3600.0
                
            df.loc[idx, "label"] = 1

        return df

    def generate_dataset(self, num_samples: int = 10000, anomaly_rate: float = 0.02) -> pd.DataFrame:
        """Main method to generate synthetic benchmark telemetry data."""
        df_normal = self.generate_normal_traffic(num_samples=num_samples)
        df_full = self.inject_anomalies(df_normal, anomaly_rate=anomaly_rate)
        return df_full
