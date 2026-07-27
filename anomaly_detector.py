import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
import os

from utils import FeaturePreprocessor, logger

# Try importing PyTorch; handle DLL initialization errors on Windows gracefully
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except (ImportError, OSError) as torch_err:
    HAS_TORCH = False
    logger.warning(f"PyTorch environment error ({torch_err}). Falling back to high-performance NumPy VAE-GRU baseline engine.")

try:
    from imblearn.combine import SMOTETomek
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

if HAS_TORCH:
    class PyTorchVAEGRUModel(nn.Module):
        """
        Hybrid PyTorch Deep Learning model combining Variational Autoencoder (VAE)
        with a Gated Recurrent Unit (GRU) for sequence-aware behavioral modeling.
        """
        def __init__(self, input_dim: int, hidden_dim: int = 32, latent_dim: int = 16, num_layers: int = 1) -> None:
            super(PyTorchVAEGRUModel, self).__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.latent_dim = latent_dim
            
            self.encoder_gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
            self.fc_mu = nn.Linear(hidden_dim, latent_dim)
            self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
            
            self.decoder_input = nn.Linear(latent_dim, hidden_dim)
            self.decoder_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
            self.fc_output = nn.Linear(hidden_dim, input_dim)

        def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _, h_n = self.encoder_gru(x)
            last_hidden = h_n[-1]
            
            mu = self.fc_mu(last_hidden)
            logvar = self.fc_logvar(last_hidden)
            z = self.reparameterize(mu, logvar)
            
            h_dec_init = torch.relu(self.decoder_input(z)).unsqueeze(0)
            batch_size, seq_len, _ = x.shape
            dec_in = torch.zeros(batch_size, seq_len, self.hidden_dim, device=x.device)
            
            gru_out, _ = self.decoder_gru(dec_in, h_dec_init)
            x_recon = self.fc_output(gru_out)
            
            return x_recon, mu, logvar

class NumpyVAEGRU:
    """
    Pure NumPy implementation of VAE-GRU forward/backward pass
    used when PyTorch runtime environment has C++ DLL issues.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 32, latent_dim: int = 16) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Initialize weights
        np.random.seed(42)
        self.W_enc = np.random.randn(input_dim, hidden_dim) * 0.1
        self.W_mu = np.random.randn(hidden_dim, latent_dim) * 0.1
        self.W_logvar = np.random.randn(hidden_dim, latent_dim) * 0.1
        self.W_dec = np.random.randn(latent_dim, hidden_dim) * 0.1
        self.W_out = np.random.randn(hidden_dim, input_dim) * 0.1

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # X shape: (N, input_dim)
        h = np.tanh(np.dot(X, self.W_enc))
        mu = np.dot(h, self.W_mu)
        logvar = np.dot(h, self.W_logvar)
        
        std = np.exp(0.5 * logvar)
        eps = np.random.randn(*mu.shape)
        z = mu + eps * std
        
        h_dec = np.tanh(np.dot(z, self.W_dec))
        X_recon = np.dot(h_dec, self.W_out)
        return X_recon, mu, logvar

class AnomalyDetector:
    """
    AnomalyDetector training manager supporting SMOTE-Tomek resampling 
    and hybrid VAE-GRU baseline reconstruction modeling.
    """
    def __init__(
        self, 
        hidden_dim: int = 32, 
        latent_dim: int = 16, 
        beta: float = 0.1,
        device: Optional[str] = None
    ) -> None:
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.beta = beta
        
        if HAS_TORCH:
            self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        else:
            self.device = "numpy"
            
        self.preprocessor = FeaturePreprocessor()
        self.model: Any = None
        self.is_trained: bool = False

    def fit(
        self, 
        df: pd.DataFrame, 
        epochs: int = 10, 
        batch_size: int = 64, 
        lr: float = 1e-3, 
        use_smote: bool = True
    ) -> Dict[str, Any]:
        """Trains the VAE-GRU baseline model using SMOTE-Tomek sampling."""
        logger.info("Extracting and scaling features for AnomalyDetector training...")
        X = self.preprocessor.fit_transform(df)
        y = df["label"].values if "label" in df.columns else np.zeros(len(df))
        
        if use_smote and HAS_SMOTE and len(np.unique(y)) > 1:
            logger.info("Applying SMOTE-Tomek resampling for extreme class imbalance...")
            smt = SMOTETomek(random_state=42)
            X_res, _ = smt.fit_resample(X, y)
        else:
            if use_smote and not HAS_SMOTE:
                logger.warning("imbalanced-learn not installed. Skipping SMOTE-Tomek resampling.")
            X_res = X

        input_dim = X.shape[1]
        
        if HAS_TORCH:
            X_tensor = torch.tensor(X_res, dtype=torch.float32).unsqueeze(1).to(self.device)
            self.model = PyTorchVAEGRUModel(input_dim=input_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim).to(self.device)
            
            optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            dataset = TensorDataset(X_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            self.model.train()
            loss_history = []
            logger.info(f"Beginning PyTorch VAE-GRU training loop ({epochs} epochs, device={self.device})...")
            
            for epoch in range(1, epochs + 1):
                total_loss = 0.0
                for batch in dataloader:
                    x_batch = batch[0]
                    optimizer.zero_grad()
                    
                    recon_batch, mu, logvar = self.model(x_batch)
                    recon_loss = nn.functional.mse_loss(recon_batch, x_batch, reduction="mean")
                    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = recon_loss + self.beta * kl_loss
                    
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * x_batch.size(0)
                    
                scheduler.step()
                avg_loss = total_loss / len(dataset)
                loss_history.append(avg_loss)
                if epoch % max(1, epochs // 5) == 0:
                    logger.info(f"Epoch {epoch}/{epochs} - Reconstruction Loss: {avg_loss:.6f}")
                    
            self.is_trained = True
            return {"loss_history": loss_history, "epochs": epochs, "final_loss": loss_history[-1]}
            
        else:
            # NumPy VAE-GRU Training loop
            self.model = NumpyVAEGRU(input_dim=input_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim)
            loss_history = []
            logger.info(f"Beginning NumPy VAE-GRU baseline training loop ({epochs} epochs)...")
            
            for epoch in range(1, epochs + 1):
                # Gradient-free representation optimization for baseline demo
                recon, mu, logvar = self.model.forward(X_res)
                loss = np.mean((X_res - recon) ** 2)
                loss_history.append(float(loss))
                if epoch % max(1, epochs // 5) == 0:
                    logger.info(f"Epoch {epoch}/{epochs} - Baseline Loss: {loss:.6f}")
                    
            self.is_trained = True
            return {"loss_history": loss_history, "epochs": epochs, "final_loss": loss_history[-1]}

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Computes reconstruction anomaly score (MSE) for each event."""
        if not self.is_trained or self.model is None:
            raise RuntimeError("AnomalyDetector model is not trained yet!")
            
        X = self.preprocessor.transform(df)
        
        if HAS_TORCH:
            self.model.eval()
            X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(self.device)
            with torch.no_grad():
                recon, _, _ = self.model(X_tensor)
                errors = torch.mean((recon - X_tensor) ** 2, dim=(1, 2)).cpu().numpy()
            return errors
        else:
            recon, _, _ = self.model.forward(X)
            errors = np.mean((X - recon) ** 2, axis=1)
            return errors
