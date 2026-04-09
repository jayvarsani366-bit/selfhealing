"""
Helper utilities for Self-Healing Network.
"""

import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import yaml


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_json(data: Any, filepath: str) -> None:
    """Save data to JSON file."""
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: str) -> Any:
    """Load data from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def timestamp_now() -> float:
    """Return current timestamp."""
    return time.time()


def normalize_data(data: np.ndarray) -> np.ndarray:
    """Min-max normalize data to [0, 1] range."""
    min_val = np.min(data, axis=0)
    max_val = np.max(data, axis=0)
    range_val = max_val - min_val
    range_val[range_val == 0] = 1  # Avoid division by zero
    return (data - min_val) / range_val


def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    """Create sequences for time-series models like LSTM."""
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i : i + seq_length])
    return np.array(sequences)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate classification metrics."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def get_fault_type_name(fault_id: int) -> str:
    """Map fault ID to human-readable name."""
    fault_map = {
        0: "Normal",
        1: "Device Overheating",
        2: "Link Failure",
        3: "Packet Loss",
        4: "Latency Spike",
        5: "Unauthorized Access",
        6: "Data Injection",
        7: "DoS Attack",
        8: "Man-in-the-Middle",
        9: "Sensor Drift",
        10: "Firmware Corruption",
    }
    return fault_map.get(fault_id, f"Unknown Fault ({fault_id})")


def get_healing_action_name(action_id: int) -> str:
    """Map healing action ID to human-readable name."""
    action_map = {
        0: "Node Reboot",
        1: "Reroute Traffic",
        2: "Load Balance",
        3: "Isolate Node",
        4: "Resource Reallocation",
        5: "Firmware Rollback",
    }
    return action_map.get(action_id, f"Unknown Action ({action_id})")
