"""
Anomaly Detection Models for SCADA/IoT Network.
Includes implementation of RF, IF, GB, and SVM.
"""

import pickle
import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from src.utils.logger import setup_logger

logger = setup_logger("anomaly_detector")

class AnomalyDetector:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        model_cfg = config.get("models", {})
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        rf_cfg = model_cfg.get("random_forest", {})
        self.random_forest = RandomForestClassifier(
            n_estimators=rf_cfg.get("n_estimators", 100),
            max_depth=rf_cfg.get("max_depth", 15),
            min_samples_split=rf_cfg.get("min_samples_split", 5),
            random_state=rf_cfg.get("random_state", 42),
            n_jobs=-1
        )
        
        if_cfg = model_cfg.get("isolation_forest", {})
        self.isolation_forest = IsolationForest(
            n_estimators=if_cfg.get("n_estimators", 100),
            contamination=if_cfg.get("contamination", 0.15),
            random_state=if_cfg.get("random_state", 42),
            n_jobs=-1
        )
        
        gb_cfg = model_cfg.get("gradient_boosting", {})
        self.gradient_boosting = GradientBoostingClassifier(
            n_estimators=gb_cfg.get("n_estimators", 200),
            learning_rate=gb_cfg.get("learning_rate", 0.1),
            max_depth=gb_cfg.get("max_depth", 5),
            random_state=42
        )
        
        svm_cfg = model_cfg.get("svm", {})
        self.svm = SVC(
            kernel=svm_cfg.get("kernel", "rbf"),
            C=svm_cfg.get("C", 1.0),
            gamma=svm_cfg.get("gamma", "scale"),
            probability=True,
            random_state=42
        )
        
        self.model_results = {}
        logger.info("AnomalyDetector initialized")

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Dict[str, float]]:
        logger.info(f"Training models on {X_train.shape[0]} samples")
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Binary labels for Isolation Forest
        y_binary = np.where(y_train > 0, -1, 1)
        
        # RF
        logger.info("Training Random Forest...")
        self.random_forest.fit(X_scaled, y_train)
        rf_train_pred = self.random_forest.predict(X_scaled)
        self.model_results["random_forest"] = {
            "train_accuracy": accuracy_score(y_train, rf_train_pred)
        }
        
        # IF
        logger.info("Training Isolation Forest...")
        self.isolation_forest.fit(X_scaled)
        if_train_pred = self.isolation_forest.predict(X_scaled)
        self.model_results["isolation_forest"] = {
            "train_accuracy": accuracy_score(y_binary, if_train_pred)
        }
        
        # GB
        logger.info("Training Gradient Boosting...")
        self.gradient_boosting.fit(X_scaled, y_train)
        gb_train_pred = self.gradient_boosting.predict(X_scaled)
        self.model_results["gradient_boosting"] = {
            "train_accuracy": accuracy_score(y_train, gb_train_pred)
        }
        
        # SVM (subset for speed)
        logger.info("Training SVM...")
        max_svm_samples = 5000
        if len(X_train) > max_svm_samples:
            indices = np.random.choice(len(X_train), max_svm_samples, replace=False)
            X_svm = X_train[indices]
            y_svm = y_train[indices]
            # BUG A1 FIXED: SVM now uses scaled data properly
            X_svm_scaled = self.scaler.transform(X_svm)
            self.svm.fit(X_svm_scaled, y_svm)
        else:
            self.svm.fit(X_scaled, y_train)
        
        svm_train_pred = self.svm.predict(X_scaled[:max_svm_samples])
        self.model_results["svm"] = {
            "train_accuracy": accuracy_score(y_train[:max_svm_samples], svm_train_pred)
        }
        
        self.is_fitted = True
        return self.model_results

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        if not self.is_fitted:
            raise RuntimeError("Models not fitted")
            
        X_scaled = self.scaler.transform(X_test)
        results = {}
        
        # RF
        rf_pred = self.random_forest.predict(X_scaled)
        results["random_forest"] = {
            "accuracy": accuracy_score(y_test, rf_pred),
            "precision": precision_score(y_test, rf_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, rf_pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y_test, rf_pred, average="weighted", zero_division=0)
        }
        
        # IF
        y_binary = np.where(y_test > 0, -1, 1)
        if_pred = self.isolation_forest.predict(X_scaled)
        # BUG A3 FIXED: Correct accuracy reporting for IF (-1 for anomaly, 1 for normal)
        results["isolation_forest"] = {
            "accuracy": accuracy_score(y_binary, if_pred)
        }
        
        # GB
        gb_pred = self.gradient_boosting.predict(X_scaled)
        results["gradient_boosting"] = {
            "accuracy": accuracy_score(y_test, gb_pred),
            "f1_score": f1_score(y_test, gb_pred, average="weighted", zero_division=0)
        }
        
        # SVM
        svm_pred = self.svm.predict(X_scaled)
        results["svm"] = {
            "accuracy": accuracy_score(y_test, svm_pred),
            "f1_score": f1_score(y_test, svm_pred, average="weighted", zero_division=0)
        }
        
        return results

    def predict(self, X: np.ndarray, method: str = "ensemble") -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Models not fitted")
            
        X_scaled = self.scaler.transform(X)
        
        if method == "random_forest":
            return self.random_forest.predict(X_scaled), np.max(self.random_forest.predict_proba(X_scaled), axis=1)
        elif method == "ensemble":
            rf_pred = self.random_forest.predict(X_scaled)
            gb_pred = self.gradient_boosting.predict(X_scaled)
            svm_pred = self.svm.predict(X_scaled)
            
            # BUG A2 FIXED: Use mode (most frequent) which avoids np.bincount issues with large/negative numbers
            all_preds = np.stack([rf_pred, gb_pred, svm_pred], axis=1)
            # Find the most frequent element in each row safely
            final_pred = np.array([np.unique(row, return_counts=True)[0][np.argmax(np.unique(row, return_counts=True)[1])] for row in all_preds])
            
            conf = (np.max(self.random_forest.predict_proba(X_scaled), axis=1) + 
                    np.max(self.gradient_boosting.predict_proba(X_scaled), axis=1) +
                    np.max(self.svm.predict_proba(X_scaled), axis=1)) / 3.0
            return final_pred, conf
        
        return self.random_forest.predict(X_scaled), np.zeros(len(X))

    def save_models(self, save_dir: str = "trained_models") -> None:
        os.makedirs(save_dir, exist_ok=True)
        with open(f"{save_dir}/rf.pkl", "wb") as f: pickle.dump(self.random_forest, f)
        with open(f"{save_dir}/if.pkl", "wb") as f: pickle.dump(self.isolation_forest, f)
        with open(f"{save_dir}/gb.pkl", "wb") as f: pickle.dump(self.gradient_boosting, f)
        with open(f"{save_dir}/svm.pkl", "wb") as f: pickle.dump(self.svm, f)
        with open(f"{save_dir}/scaler.pkl", "wb") as f: pickle.dump(self.scaler, f)

    def load_models(self, load_dir: str = "trained_models") -> None:
        with open(f"{load_dir}/rf.pkl", "rb") as f: self.random_forest = pickle.load(f)
        with open(f"{load_dir}/if.pkl", "rb") as f: self.isolation_forest = pickle.load(f)
        with open(f"{load_dir}/gb.pkl", "rb") as f: self.gradient_boosting = pickle.load(f)
        with open(f"{load_dir}/svm.pkl", "rb") as f: self.svm = pickle.load(f)
        with open(f"{load_dir}/scaler.pkl", "rb") as f: self.scaler = pickle.load(f)
        self.is_fitted = True
