"""
Dataset Generator for Self-Healing SCADA/IoT Network

Generates synthetic training and testing datasets with:
- Normal network traffic patterns
- Various fault/attack scenarios
- Time-series features for LSTM training
- Labeled data for supervised learning
- Unlabeled data for unsupervised anomaly detection

Based on the research paper: "Self-Healing Networks with AI-Based Fault Prediction in IoT Ecosystems"
"""

import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.simulator.scada_network import (
    FaultType,
    SCADANetworkSimulator,
)
from src.utils.logger import setup_logger

logger = setup_logger("dataset_generator")


class DatasetGenerator:
    """
    Generates synthetic datasets for training ML/DL models.

    Features generated per sample:
    - cpu_usage: CPU utilization percentage
    - memory_usage: Memory utilization percentage
    - temperature: Device temperature in Celsius
    - network_latency: Network latency in ms
    - packet_loss_rate: Rate of packet loss (0-1)
    - bandwidth_utilization: Link bandwidth usage (0-1)
    - num_active_connections: Number of active network connections
    - bytes_sent: Data bytes transmitted
    - bytes_received: Data bytes received
    - error_rate: Error rate in communication
    - uptime: Device uptime in seconds
    - sensor_value: Primary sensor reading
    - sensor_deviation: Deviation from normal sensor range
    - request_rate: Requests per second
    - response_time: Average response time
    - auth_failures: Number of authentication failures
    - protocol_violations: Number of protocol violations
    - firmware_version: Firmware version (encoded)
    - signal_strength: Wireless signal strength (dBm)
    - power_consumption: Power consumption in watts
    """

    FEATURE_NAMES = [
        "cpu_usage", "memory_usage", "temperature", "network_latency",
        "packet_loss_rate", "bandwidth_utilization", "num_active_connections",
        "bytes_sent", "bytes_received", "error_rate", "uptime",
        "sensor_value", "sensor_deviation", "request_rate", "response_time",
        "auth_failures", "protocol_violations", "firmware_version",
        "signal_strength", "power_consumption",
    ]

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the dataset generator.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        data_cfg = config.get("data_generation", {})
        self.normal_samples = data_cfg.get("normal_samples", 10000)
        self.attack_samples = data_cfg.get("attack_samples", 3000)
        self.noise_level = data_cfg.get("noise_level", 0.05)
        self.time_window = data_cfg.get("time_window", 60)
        self.sampling_rate = data_cfg.get("sampling_rate", 1.0)

        self.simulator = SCADANetworkSimulator(config)
        logger.info(
            f"DatasetGenerator initialized: "
            f"{self.normal_samples} normal, {self.attack_samples} attack samples"
        )

    def generate_normal_sample(self) -> np.ndarray:
        """Generate a single normal traffic sample."""
        return np.array([
            random.gauss(30, 8),                # cpu_usage
            random.gauss(35, 7),                 # memory_usage
            random.gauss(35, 5),                 # temperature
            random.gauss(10, 3),                 # network_latency
            max(0, random.gauss(0.005, 0.003)),  # packet_loss_rate
            random.gauss(0.3, 0.1),              # bandwidth_utilization
            random.randint(5, 30),               # num_active_connections
            random.gauss(50000, 15000),           # bytes_sent
            random.gauss(45000, 12000),           # bytes_received
            max(0, random.gauss(0.01, 0.005)),   # error_rate
            random.uniform(100, 86400),           # uptime
            random.gauss(50, 10),                 # sensor_value
            random.gauss(0, 2),                   # sensor_deviation
            random.gauss(20, 5),                  # request_rate
            random.gauss(50, 10),                 # response_time
            max(0, random.gauss(0, 0.5)),         # auth_failures
            max(0, random.gauss(0, 0.3)),         # protocol_violations
            random.choice([1.0, 1.1, 1.2, 2.0]), # firmware_version
            random.gauss(-40, 5),                 # signal_strength
            random.gauss(5, 1),                   # power_consumption
        ])

    def generate_fault_sample(self, fault_type: FaultType) -> np.ndarray:
        """
        Generate a single fault/anomaly sample for a specific fault type.

        Args:
            fault_type: Type of fault to simulate

        Returns:
            Feature vector as numpy array
        """
        # Start with normal baseline
        sample = self.generate_normal_sample()

        if fault_type == FaultType.DEVICE_OVERHEATING:
            sample[0] = random.gauss(90, 5)      # High CPU
            sample[1] = random.gauss(85, 5)      # High memory
            sample[2] = random.gauss(85, 10)     # High temperature
            sample[19] = random.gauss(15, 3)     # High power

        elif fault_type == FaultType.LINK_FAILURE:
            sample[3] = random.gauss(500, 200)   # Very high latency
            sample[4] = random.gauss(0.5, 0.2)   # High packet loss
            sample[7] = random.gauss(1000, 500)  # Very low bytes sent
            sample[8] = random.gauss(500, 200)   # Very low bytes received
            sample[9] = random.gauss(0.5, 0.15)  # High error rate

        elif fault_type == FaultType.PACKET_LOSS:
            sample[4] = random.gauss(0.4, 0.15)  # High packet loss
            sample[9] = random.gauss(0.3, 0.1)   # High error rate
            sample[14] = random.gauss(200, 50)   # High response time

        elif fault_type == FaultType.LATENCY_SPIKE:
            sample[3] = random.gauss(300, 100)   # Very high latency
            sample[14] = random.gauss(300, 80)   # Very high response time
            sample[5] = random.gauss(0.8, 0.1)   # High bandwidth utilization

        elif fault_type == FaultType.UNAUTHORIZED_ACCESS:
            sample[0] = random.gauss(70, 10)     # Elevated CPU
            sample[1] = random.gauss(75, 8)      # Elevated memory
            sample[15] = random.gauss(10, 3)     # Many auth failures
            sample[16] = random.gauss(5, 2)      # Protocol violations
            sample[13] = random.gauss(80, 20)    # High request rate

        elif fault_type == FaultType.DATA_INJECTION:
            sample[11] = random.gauss(200, 50)   # Abnormal sensor value
            sample[12] = random.gauss(50, 15)    # High sensor deviation
            sample[16] = random.gauss(8, 3)      # Protocol violations
            sample[8] = random.gauss(100000, 30000)  # High bytes received

        elif fault_type == FaultType.DOS_ATTACK:
            sample[0] = random.gauss(95, 3)      # Near 100% CPU
            sample[1] = random.gauss(92, 4)      # Near 100% memory
            sample[5] = random.gauss(0.95, 0.03) # Near 100% bandwidth
            sample[6] = random.randint(100, 500)  # Many connections
            sample[13] = random.gauss(500, 100)  # Very high request rate
            sample[14] = random.gauss(1000, 200) # Very high response time

        elif fault_type == FaultType.MAN_IN_THE_MIDDLE:
            sample[3] = random.gauss(100, 30)    # Elevated latency
            sample[7] = random.gauss(80000, 20000)  # Modified bytes sent
            sample[8] = random.gauss(90000, 25000)  # Modified bytes received
            sample[15] = random.gauss(3, 1)      # Some auth failures
            sample[16] = random.gauss(4, 2)      # Protocol violations

        elif fault_type == FaultType.SENSOR_DRIFT:
            sample[11] = random.gauss(80, 15)    # Drifted sensor value
            sample[12] = random.gauss(30, 10)    # High sensor deviation
            sample[9] = random.gauss(0.05, 0.02) # Slightly elevated error

        elif fault_type == FaultType.FIRMWARE_CORRUPTION:
            sample[0] = random.gauss(65, 10)     # Elevated CPU
            sample[9] = random.gauss(0.2, 0.08)  # Elevated error rate
            sample[17] = 0.0                     # Corrupted firmware version
            sample[16] = random.gauss(10, 3)     # Many protocol violations

        # Add noise
        noise = np.random.normal(0, self.noise_level, len(sample))
        sample = sample + noise * np.abs(sample)

        return sample

    def generate_dataset(self, save_path: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate complete training and testing datasets.

        Args:
            save_path: Directory to save generated datasets

        Returns:
            Tuple of (training DataFrame, testing DataFrame)
        """
        logger.info("Generating dataset...")
        os.makedirs(save_path, exist_ok=True)

        all_features = []
        all_labels = []

        # Generate normal samples
        logger.info(f"Generating {self.normal_samples} normal samples...")
        for _ in range(self.normal_samples):
            sample = self.generate_normal_sample()
            all_features.append(sample)
            all_labels.append(0)  # Normal = 0

        # Generate fault samples (evenly distributed across fault types)
        fault_types = [ft for ft in FaultType if ft != FaultType.NONE]
        samples_per_fault = self.attack_samples // len(fault_types)

        for fault_type in fault_types:
            logger.info(f"Generating {samples_per_fault} samples for {fault_type.name}...")
            for _ in range(samples_per_fault):
                sample = self.generate_fault_sample(fault_type)
                all_features.append(sample)
                all_labels.append(fault_type.value)

        # Create DataFrame
        features_array = np.array(all_features)
        df = pd.DataFrame(features_array, columns=self.FEATURE_NAMES)
        df["fault_label"] = all_labels
        df["is_anomaly"] = (df["fault_label"] > 0).astype(int)

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # Split into train/test (80/20)
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx].reset_index(drop=True)
        test_df = df.iloc[split_idx:].reset_index(drop=True)

        # Save
        train_path = os.path.join(save_path, "train_dataset.csv")
        test_path = os.path.join(save_path, "test_dataset.csv")
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        logger.info(
            f"Dataset generated: {len(train_df)} train, {len(test_df)} test samples. "
            f"Saved to {save_path}/"
        )

        return train_df, test_df

    def generate_time_series_dataset(
        self, num_sequences: int = 1000, seq_length: int = 30, save_path: str = "data"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate time-series dataset for LSTM model.

        Args:
            num_sequences: Number of time-series sequences to generate
            seq_length: Length of each sequence
            save_path: Directory to save generated datasets

        Returns:
            Tuple of (X_train, y_train, X_test, y_test) numpy arrays
        """
        logger.info(f"Generating time-series dataset: {num_sequences} sequences of length {seq_length}")
        os.makedirs(save_path, exist_ok=True)

        sequences = []
        labels = []

        fault_types = [ft for ft in FaultType if ft != FaultType.NONE]

        for i in range(num_sequences):
            # 70% normal sequences, 30% fault sequences
            if random.random() < 0.7:
                # Normal sequence
                seq = np.array([self.generate_normal_sample() for _ in range(seq_length)])
                label = 0
            else:
                # Fault sequence: starts normal then transitions to fault
                fault_type = random.choice(fault_types)
                transition_point = random.randint(seq_length // 3, 2 * seq_length // 3)

                seq = []
                for t in range(seq_length):
                    if t < transition_point:
                        seq.append(self.generate_normal_sample())
                    else:
                        # Gradually increase fault severity
                        severity = (t - transition_point) / (seq_length - transition_point)
                        normal = self.generate_normal_sample()
                        fault = self.generate_fault_sample(fault_type)
                        blended = normal * (1 - severity) + fault * severity
                        seq.append(blended)

                seq = np.array(seq)
                label = fault_type.value

            sequences.append(seq)
            labels.append(label)

        X = np.array(sequences)
        y = np.array(labels)

        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]

        # Split
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Save
        np.save(os.path.join(save_path, "X_train_ts.npy"), X_train)
        np.save(os.path.join(save_path, "y_train_ts.npy"), y_train)
        np.save(os.path.join(save_path, "X_test_ts.npy"), X_test)
        np.save(os.path.join(save_path, "y_test_ts.npy"), y_test)

        logger.info(
            f"Time-series dataset: X_train={X_train.shape}, X_test={X_test.shape}"
        )

        return X_train, y_train, X_test, y_test

    def generate_streaming_data(self, num_steps: int = 100,
                                fault_probability: float = 0.1) -> List[Dict[str, Any]]:
        """
        Generate streaming data with occasional faults for real-time testing.

        Args:
            num_steps: Number of time steps to simulate
            fault_probability: Probability of fault at each step

        Returns:
            List of data points with features and labels
        """
        data_stream = []
        fault_types = [ft for ft in FaultType if ft != FaultType.NONE]

        for step in range(num_steps):
            if random.random() < fault_probability:
                fault_type = random.choice(fault_types)
                features = self.generate_fault_sample(fault_type)
                label = fault_type.value
            else:
                features = self.generate_normal_sample()
                label = 0

            data_point = {
                "timestamp": step,
                "features": features.tolist(),
                "label": label,
                "is_anomaly": label > 0,
            }
            data_stream.append(data_point)

        return data_stream
