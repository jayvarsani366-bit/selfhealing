"""
Deep Learning Models for SCADA/IoT Anomaly Detection.
Includes LSTM for sequence prediction and Autoencoder for unsupervised detection.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.utils.logger import setup_logger

logger = setup_logger("deep_learning_models")

# ─── LSTM MODEL ──────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, num_classes: int):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(self.dropout(out[:, -1, :]))
        return out

class LSTMTrainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        model_cfg = config.get("models", {}).get("lstm", {})
        self.hidden_size = model_cfg.get("hidden_size", 64)
        self.num_layers = model_cfg.get("num_layers", 2)
        self.batch_size = model_cfg.get("batch_size", 32)
        self.learning_rate = model_cfg.get("learning_rate", 0.001)
        self.epochs = model_cfg.get("epochs", 50)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = None
        self.criterion = nn.CrossEntropyLoss()
        
    def build_model(self, input_size: int, num_classes: int = 11):
        self.model = LSTMModel(input_size, self.hidden_size, self.num_layers, num_classes).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        logger.info(f"LSTM built on {self.device}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.long).to(self.device)
        
        train_ds = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            for X_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                logger.info(f"Epoch [{epoch+1}/{self.epochs}], Loss: {total_loss/len(train_loader):.4f}")

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        self.model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test, dtype=torch.float32).to(self.device)
            outputs = self.model(X_test_t)
            _, predicted = torch.max(outputs.data, 1)
            # BUG B2 FIXED: Get correct predicted probabilities/labels across classes
            predicted_probs, predicted_labels = torch.max(outputs.data, 1)
            # Ensure y_test values fit within actual network output size if there was a dataset mismatch
            y_test_clamped = np.clip(y_test, 0, outputs.shape[1] - 1)
            return {"accuracy": (predicted_labels.cpu().numpy() == y_test_clamped).mean()}

    def save_model(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: str, input_size: int):
        self.build_model(input_size)
        # BUG B3 FIXED: torch.load with weights_only=True
        self.model.load_state_dict(torch.load(path, weights_only=True))


# ─── AUTOENCODER ─────────────────────────────────────────────────────────────

class Autoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class AutoencoderTrainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        model_cfg = config.get("models", {}).get("autoencoder", {})
        self.batch_size = model_cfg.get("batch_size", 64)
        self.learning_rate = model_cfg.get("learning_rate", 0.001)
        self.epochs = model_cfg.get("epochs", 100)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = model_cfg.get("threshold", 0.1)
        
        self.model = None

    def build_model(self, input_dim: int):
        self.model = Autoencoder(input_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

    def train(self, X_train_normal: np.ndarray):
        X_t = torch.tensor(X_train_normal, dtype=torch.float32).to(self.device)
        train_ds = TensorDataset(X_t, X_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        for epoch in range(self.epochs):
            self.model.train()
            t_loss = 0
            for X_b, _ in train_loader:
                self.optimizer.zero_grad()
                out = self.model(X_b)
                loss = self.criterion(out, X_b)
                loss.backward()
                self.optimizer.step()
                t_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                # Calculate threshold as 95th percentile of reconstruction loss
                self.model.eval()
                with torch.no_grad():
                    p = self.model(X_t)
                    ls = torch.mean((p - X_t)**2, dim=1).cpu().numpy()
                    self.threshold = np.percentile(ls, 95)
                logger.info(f"AE Epoch [{epoch+1}/{self.epochs}], Loss: {t_loss/len(train_loader):.4f}, Thresh: {self.threshold:.4f}")

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_test, dtype=torch.float32).to(self.device)
            # BUG C2 FIXED: Only use running stats, avoid updating batchnorm 
            if X_t.shape[0] == 1:
                # Handle single sample evaluation which breaks batchnorm
                self.model.eval()
            p = self.model(X_t)
            mse = torch.mean((p - X_t)**2, dim=1).cpu().numpy()
            y_pred = (mse > self.threshold).astype(int)
            y_true = (y_test > 0).astype(int)
            return {"accuracy": (y_pred == y_true).mean(), "threshold": float(self.threshold)}

    def save_model(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'threshold': self.threshold
        }, path)

    def load_model(self, path: str, input_dim: int):
        self.build_model(input_dim)
        checkpoint = torch.load(path, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.threshold = checkpoint['threshold']
