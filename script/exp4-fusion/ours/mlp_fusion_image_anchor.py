#!/usr/bin/env python3
"""
Train MLP classifier with image-text fusion for binary screening task.

Design:
1. Image fusion (UV anchor): UV + gated residual add-ons from Cross/White → z_img (512 dim)
2. Text projection: text_emb (3584) → MLP → Δ_text_img (512 dim)
3. Residual fusion: fused = z_img + g_text * Δ_text_img   (addition, not concatenation)
4. Classifier: fused (512) → MLP → binary logits

Supports:
- Text embeddings: qwen2.5-7b-no-instruct v1.2 full mean (report_only / with_schema)
- Image embeddings: panderm-clip-16 (Cross, UV, White)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
from datetime import datetime
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


# Image types available
IMAGE_TYPES = ['Cross', 'UV', 'White']

# Text embedding dimensions
TEXT_EMB_DIM = 3584  # Qwen2.5-7B embedding dimension
IMAGE_EMB_DIM = 512  # Panderm-clip-16 embedding dimension


# ============================================================================
# Image Fusion Classes (copied from mlp_image_late_fusion.py)
# ============================================================================

class GatedFusionClassifier(BaseEstimator, ClassifierMixin):
    """Gated fusion: Feature-level gating with learned attention weights."""
    def __init__(self, single_embed_dim, hidden_layers=(128, 64), max_iter=500, random_state=42, gate_type='scalar'):
        self.single_embed_dim = single_embed_dim
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.random_state = random_state
        self.gate_type = gate_type
        self.gate_net_ = None
        self.classifier_ = None
    
    def fit(self, X_list, y):
        """X_list: list of arrays, each is [n_samples, embed_dim] for one modality"""
        n_modalities = len(X_list)
        n_samples = X_list[0].shape[0]
        
        # Standardize each modality separately
        scalers = []
        X_scaled_list = []
        for X in X_list:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            scalers.append(scaler)
            X_scaled_list.append(X_scaled)
        
        # Build and train gate network
        from sklearn.neural_network import MLPRegressor
        X_concat = np.concatenate(X_scaled_list, axis=1)
        
        if self.gate_type == 'scalar':
            self.gate_net_ = MLPRegressor(
                hidden_layer_sizes=(32,),
                max_iter=100,
                random_state=self.random_state,
                early_stopping=False
            )
            gate_target = np.ones((n_samples, n_modalities)) / n_modalities
            self.gate_net_.fit(X_concat, gate_target)
        else:
            self.gate_net_ = MLPRegressor(
                hidden_layer_sizes=(64,),
                max_iter=100,
                random_state=self.random_state,
                early_stopping=False
            )
            gate_target = np.ones((n_samples, n_modalities * self.single_embed_dim)) / n_modalities
            self.gate_net_.fit(X_concat, gate_target)
        
        # Fuse features using gates
        X_fused = self._fuse_features(X_scaled_list)
        
        # Train final classifier on fused features
        self.classifier_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=False,
            verbose=False
        )
        self.classifier_.fit(X_fused, y)
        self.scalers_ = scalers
        return self
    
    def _fuse_features(self, X_list):
        """Fuse features using learned gates"""
        n_modalities = len(X_list)
        n_samples = X_list[0].shape[0]
        
        X_concat = np.concatenate(X_list, axis=1)
        
        if self.gate_type == 'scalar':
            gate_weights = self.gate_net_.predict(X_concat)
            exp_weights = np.exp(gate_weights - np.max(gate_weights, axis=1, keepdims=True))
            gate_weights = exp_weights / np.sum(exp_weights, axis=1, keepdims=True)
            
            X_fused = np.zeros((n_samples, self.single_embed_dim))
            for i, X in enumerate(X_list):
                X_fused += gate_weights[:, i:i+1] * X
        else:
            gate_vectors = self.gate_net_.predict(X_concat)
            gate_vectors = gate_vectors.reshape(n_samples, n_modalities, self.single_embed_dim)
            exp_gates = np.exp(gate_vectors - np.max(gate_vectors, axis=1, keepdims=True))
            gate_vectors = exp_gates / np.sum(exp_gates, axis=1, keepdims=True)
            
            X_array = np.stack(X_list, axis=1)
            X_fused = np.sum(gate_vectors * X_array, axis=1)
        
        return X_fused
    
    def predict_proba(self, X_list):
        X_scaled_list = [scaler.transform(X) for scaler, X in zip(self.scalers_, X_list)]
        X_fused = self._fuse_features(X_scaled_list)
        return self.classifier_.predict_proba(X_fused)
    
    def predict(self, X_list):
        proba = self.predict_proba(X_list)
        return (proba[:, 1] > 0.5).astype(int)


class AttentionFusionClassifier(BaseEstimator, ClassifierMixin):
    """Attention-based fusion: Treat modalities as tokens, use self-attention."""
    def __init__(self, single_embed_dim, hidden_layers=(128, 64), max_iter=500, random_state=42):
        self.single_embed_dim = single_embed_dim
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.random_state = random_state
        self.attention_net_ = None
        self.classifier_ = None
    
    def fit(self, X_list, y):
        """Train attention mechanism and final classifier"""
        scalers = []
        X_scaled_list = []
        
        for X in X_list:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            scalers.append(scaler)
            X_scaled_list.append(X_scaled)
        
        X_concat = np.concatenate(X_scaled_list, axis=1)
        n_modalities = len(X_list)
        n_samples = X_list[0].shape[0]
        
        from sklearn.neural_network import MLPRegressor
        self.attention_net_ = MLPRegressor(
            hidden_layer_sizes=(32,),
            max_iter=100,
            random_state=self.random_state,
            early_stopping=False
        )
        attention_target = np.ones((n_samples, n_modalities)) / n_modalities
        self.attention_net_.fit(X_concat, attention_target)
        
        X_fused = self._attention_fuse(X_scaled_list)
        
        self.classifier_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=False,
            verbose=False
        )
        self.classifier_.fit(X_fused, y)
        self.scalers_ = scalers
        return self
    
    def _attention_fuse(self, X_list):
        """Fuse using attention mechanism"""
        n_modalities = len(X_list)
        n_samples = X_list[0].shape[0]
        
        X_concat = np.concatenate(X_list, axis=1)
        attention_weights = self.attention_net_.predict(X_concat)
        exp_weights = np.exp(attention_weights - np.max(attention_weights, axis=1, keepdims=True))
        attention_weights = exp_weights / np.sum(exp_weights, axis=1, keepdims=True)
        
        X_fused = np.zeros((n_samples, self.single_embed_dim))
        for i, X in enumerate(X_list):
            X_fused += attention_weights[:, i:i+1] * X
        
        return X_fused
    
    def predict_proba(self, X_list):
        X_scaled_list = [scaler.transform(X) for scaler, X in zip(self.scalers_, X_list)]
        X_fused = self._attention_fuse(X_scaled_list)
        return self.classifier_.predict_proba(X_fused)
    
    def predict(self, X_list):
        proba = self.predict_proba(X_list)
        return (proba[:, 1] > 0.5).astype(int)


class LateFusionClassifier(BaseEstimator, ClassifierMixin):
    """Late fusion: Each modality has its own head, then weighted average of predictions."""
    def __init__(self, single_embed_dim, hidden_layers=(128, 64), max_iter=500, random_state=42):
        self.single_embed_dim = single_embed_dim
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.random_state = random_state
        self.heads_ = []
        self.weights_ = None
    
    def fit(self, X_list, y):
        """X_list: list of arrays, each is [n_samples, embed_dim] for one modality"""
        n_modalities = len(X_list)
        
        self.heads_ = []
        scalers = []
        for i, X in enumerate(X_list):
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            scalers.append(scaler)
            head = MLPClassifier(
                hidden_layer_sizes=self.hidden_layers,
                max_iter=self.max_iter,
                random_state=self.random_state,
                early_stopping=False,
                verbose=False
            )
            head.fit(X_scaled, y)
            self.heads_.append(head)
        
        self.weights_ = np.ones(n_modalities) / n_modalities
        self.scalers_ = scalers
        return self
    
    def predict_proba(self, X_list):
        """Get predictions from each head and fuse"""
        n_samples = X_list[0].shape[0]
        predictions = []
        
        for head, scaler, X in zip(self.heads_, self.scalers_, X_list):
            X_scaled = scaler.transform(X)
            proba = head.predict_proba(X_scaled)[:, 1]
            predictions.append(proba)
        
        predictions = np.array(predictions)
        fused = np.dot(self.weights_, predictions)
        return np.column_stack([1 - fused, fused])
    
    def predict(self, X_list):
        proba = self.predict_proba(X_list)
        return (proba[:, 1] > 0.5).astype(int)
    
    def _fuse_features(self, X_list):
        """For compatibility, return mean of features (already scaled)"""
        # X_list is already scaled, just return mean
        return np.mean(X_list, axis=0)


def load_image_embeddings(embed_dir: Path, pids: list, image_types: list = None, return_separate: bool = False) -> tuple:
    """Load image embeddings for given PIDs and image types."""
    if image_types is None:
        image_types = IMAGE_TYPES
    
    embeddings = []
    missing = []
    
    for pid in pids:
        pid_embs = []
        pid_missing = False
        
        for img_type in image_types:
            embed_file = embed_dir / f"{pid}-{img_type}.npy"
            if embed_file.exists():
                emb = np.load(embed_file).astype(np.float32)
                if not np.all(np.isfinite(emb)):
                    print(f"  ⚠️  Invalid values (NaN/inf) in embedding for {pid}-{img_type}, skipping.")
                    pid_missing = True
                    break
                pid_embs.append(emb)
            else:
                pid_missing = True
                break
        
        if pid_missing or len(pid_embs) != len(image_types):
            missing.append(pid)
            embeddings.append(None)
        else:
            if return_separate:
                embeddings.append(tuple(pid_embs))
            else:
                if len(pid_embs) > 1:
                    combined_emb = np.concatenate(pid_embs, axis=0)
                else:
                    combined_emb = pid_embs[0]
                embeddings.append(combined_emb)
    
    if missing:
        print(f"  ⚠️  Missing image embeddings for {len(missing)} PIDs: {missing[:5]}...")
    
    return embeddings, missing


def load_text_embeddings(embed_dir: Path, pids: list) -> tuple:
    """Load text embeddings for given PIDs.
    
    Note: NaN/inf values are not fixed here, but will be fixed later
    in the unified data validation step (consistent with mlp_qwen.py).
    """
    embeddings = []
    missing = []
    
    for pid in pids:
        embed_file = embed_dir / f"{pid}.npy"
        if embed_file.exists():
            emb = np.load(embed_file).astype(np.float32)
            embeddings.append(emb)
        else:
            missing.append(pid)
            embeddings.append(None)
    
    if missing:
        print(f"  ⚠️  Missing text embeddings for {len(missing)} PIDs: {missing[:5]}...")
    
    return embeddings, missing


def load_fold_data(splits_dir: Path, fold_idx: int) -> tuple:
    """Load train/valid/test splits for a fold."""
    fold_dir = splits_dir / f"fold{fold_idx}"
    
    train_labels = pd.read_csv(fold_dir / "train_labels.csv")
    valid_labels = pd.read_csv(fold_dir / "valid_labels.csv")
    test_labels = pd.read_csv(fold_dir / "test_labels.csv")
    
    return (
        train_labels['ID'].tolist(),
        train_labels['label'].values,
        valid_labels['ID'].tolist(),
        valid_labels['label'].values,
        test_labels['ID'].tolist(),
        test_labels['label'].values
    )


def evaluate_model(y_true, y_pred, y_proba=None):
    """Evaluate model and return metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_proba is not None:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['auc'] = np.nan
    
    cm = confusion_matrix(y_true, y_pred)
    metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'] = cm.ravel()
    
    return metrics


def print_metrics(metrics, prefix=""):
    """Print metrics in a formatted way."""
    print(f"\n{prefix} Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:   {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1']:.4f}")
    if 'auc' in metrics and not np.isnan(metrics['auc']):
        print(f"  AUC-ROC:   {metrics['auc']:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={metrics['tn']}, FP={metrics['fp']}")
    print(f"    FN={metrics['fn']}, TP={metrics['tp']}")


class ImageTextFusionNet(nn.Module):
    """PyTorch model for end-to-end image-text fusion."""
    def __init__(self, image_fused_dim=512, text_dim=3584, projection_hidden=(512,),
                 classifier_hidden=(128, 64), dropout=0.3, image_mode='uv_addon_cross_white'):
        super(ImageTextFusionNet, self).__init__()
        self.image_mode = image_mode
        self.use_cross = image_mode in ("uv_addon_cross", "uv_addon_cross_white")
        self.use_white = image_mode in ("uv_addon_white", "uv_addon_cross_white")

        # UV-anchor image add-on block.
        self.uv_proj = nn.Sequential(
            nn.Linear(image_fused_dim, image_fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(image_fused_dim, image_fused_dim),
        )

        if self.use_cross:
            self.cross_adapter = nn.Sequential(
                nn.Linear(image_fused_dim * 3, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, image_fused_dim),
            )
            self.cross_gate = nn.Sequential(
                nn.Linear(image_fused_dim * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        if self.use_white:
            self.white_adapter = nn.Sequential(
                nn.Linear(image_fused_dim * 3, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, image_fused_dim),
            )
            self.white_gate = nn.Sequential(
                nn.Linear(image_fused_dim * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        # Text -> image projector (residual add-on in image space).
        # Add LayerNorm for better training stability
        text_to_image_layers = []
        prev_dim = text_dim
        for hidden_dim in projection_hidden:
            text_to_image_layers.append(nn.Linear(prev_dim, hidden_dim))
            text_to_image_layers.append(nn.LayerNorm(hidden_dim))
            text_to_image_layers.append(nn.ReLU())
            text_to_image_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        text_to_image_layers.append(nn.Linear(prev_dim, image_fused_dim))
        self.text_to_image = nn.Sequential(*text_to_image_layers)

        # Image-anchor gate: z = z_img + g_text * delta_text_img.
        self.text_gate = nn.Sequential(
            nn.Linear(image_fused_dim + image_fused_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        # Add LayerNorm for better training stability
        self.classifier = nn.Sequential(
            nn.Linear(image_fused_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )
    
    def forward(self, x_cross, x_uv, x_white, text):
        z_img = self.uv_proj(x_uv)
        g_cross = None
        g_white = None

        if self.use_cross:
            cross_in = torch.cat([x_cross, x_uv, x_cross - x_uv], dim=1)
            delta_cross = self.cross_adapter(cross_in)
            g_cross = self.cross_gate(torch.cat([x_uv, delta_cross], dim=1)).squeeze(1)
            z_img = z_img + g_cross.unsqueeze(1) * delta_cross

        if self.use_white:
            white_in = torch.cat([x_white, x_uv, x_white - x_uv], dim=1)
            delta_white = self.white_adapter(white_in)
            g_white = self.white_gate(torch.cat([x_uv, delta_white], dim=1)).squeeze(1)
            z_img = z_img + g_white.unsqueeze(1) * delta_white

        delta_text_img = self.text_to_image(text)
        g_text = self.text_gate(torch.cat([z_img, delta_text_img], dim=1)).squeeze(1)
        fused = z_img + g_text.unsqueeze(1) * delta_text_img
        logits = self.classifier(fused)
        return logits, g_cross, g_white, g_text


class ImageTextFusionDataset(Dataset):
    """Dataset for image-text fusion."""
    def __init__(self, x_cross, x_uv, x_white, text, labels):
        self.x_cross = torch.FloatTensor(x_cross)
        self.x_uv = torch.FloatTensor(x_uv)
        self.x_white = torch.FloatTensor(x_white)
        self.text = torch.FloatTensor(text)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.x_cross[idx], self.x_uv[idx], self.x_white[idx], self.text[idx], self.labels[idx]


class ImageTextFusionClassifier(BaseEstimator, ClassifierMixin):
    """Image-Text Fusion Classifier with end-to-end training.
    
    Architecture:
    1. Image fusion: Cross/UV/White -> image anchor z_img (512 dim)
    2. Text projection: 3584 -> 512 to form delta_text_img
    3. Residual fusion: z = z_img + g_text * delta_text_img
    4. Final classifier on fused image-space representation
    
    Uses PyTorch for end-to-end training (no MSE loss for projection).
    """
    def __init__(self, image_fusion_method='gated_scalar', final_fusion_method='residual_gate',
                 hidden_layers=(128, 64), max_iter=500, random_state=42, 
                 batch_size=32, learning_rate=0.001, device='cpu',
                 gate_lambda=1e-3, early_stopping_patience=20, dropout=0.3):
        self.image_fusion_method = image_fusion_method
        self.final_fusion_method = final_fusion_method
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.random_state = random_state
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.gate_lambda = gate_lambda
        self.early_stopping_patience = early_stopping_patience
        self.dropout = dropout
        # Auto-detect device if 'auto' is specified
        if device == 'auto' or device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Image fusion model
        self.image_fusion_ = None
        # PyTorch model (projection + classifier)
        self.model_ = None
        # Scalers
        self.image_scalers_ = None
        self.text_scaler_ = None
        self.best_state_dict_ = None
        self.best_val_auc_ = float("-inf")
        self.last_val_gate_stats_ = {}
        self.last_test_gate_stats_ = {}
    
    def fit(self, X_image_list, X_text, y, X_val_image_list=None, X_val_text=None, y_val=None):
        """Fit the model with end-to-end training.
        
        Args:
            X_image_list: List of image embeddings for each modality [X_cross, X_uv, X_white]
            X_text: Text embeddings [n_samples, 3584]
            y: Labels [n_samples]
        """
        n_samples = X_text.shape[0]
        n_image_modalities = len(X_image_list)
        
        # Set random seeds for reproducibility
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.random_state)
        
        # Step 1: Per-modality standardization (train-only fit)
        print("  Step 1: Standardizing image/text embeddings...")
        
        # Standardize image embeddings
        image_scalers = []
        X_image_scaled_list = []
        for X_img in X_image_list:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_img)
            image_scalers.append(scaler)
            X_image_scaled_list.append(X_scaled)
        
        X_cross_scaled, X_uv_scaled, X_white_scaled = X_image_scaled_list
        
        # Standardize text embeddings
        self.text_scaler_ = StandardScaler()
        X_text_scaled = self.text_scaler_.fit_transform(X_text)

        has_val = X_val_image_list is not None and X_val_text is not None and y_val is not None and len(y_val) > 0
        if has_val:
            X_val_image_scaled_list = [
                scaler.transform(X_img) for scaler, X_img in zip(image_scalers, X_val_image_list)
            ]
            X_val_cross_scaled, X_val_uv_scaled, X_val_white_scaled = X_val_image_scaled_list
            X_val_text_scaled = self.text_scaler_.transform(X_val_text)
            y_val = np.asarray(y_val)
        
        # Step 2: End-to-end training (projection + classifier together)
        print("  Step 2: End-to-end training (projection + classifier)...")
        print(f"    Device: {self.device}")
        print(f"    Batch size: {self.batch_size}")
        print(f"    Learning rate: {self.learning_rate}")
        print(f"    Max iterations: {self.max_iter}")
        
        # Initialize model
        self.model_ = ImageTextFusionNet(
            image_fused_dim=X_cross_scaled.shape[1],
            text_dim=X_text_scaled.shape[1],
            projection_hidden=(512,),
            classifier_hidden=self.hidden_layers,
            dropout=self.dropout,
            image_mode=self.image_fusion_method,
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        
        # Create dataset and dataloader
        dataset = ImageTextFusionDataset(X_cross_scaled, X_uv_scaled, X_white_scaled, X_text_scaled, y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Training loop
        self.model_.train()
        best_state = None
        best_val_auc = float("-inf")
        epochs_without_improve = 0
        for epoch in range(self.max_iter):
            total_loss = 0.0
            for batch_cross, batch_uv, batch_white, batch_text, batch_labels in dataloader:
                batch_cross = batch_cross.to(self.device)
                batch_uv = batch_uv.to(self.device)
                batch_white = batch_white.to(self.device)
                batch_text = batch_text.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                logits, g_cross, g_white, g_text = self.model_(batch_cross, batch_uv, batch_white, batch_text)
                ce_loss = criterion(logits, batch_labels)
                gate_reg = g_text.mean()
                if g_cross is not None:
                    gate_reg = gate_reg + g_cross.mean()
                if g_white is not None:
                    gate_reg = gate_reg + g_white.mean()
                loss = ce_loss + self.gate_lambda * gate_reg
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)

            if has_val:
                self.model_.eval()
                with torch.no_grad():
                    val_cross_tensor = torch.FloatTensor(X_val_cross_scaled).to(self.device)
                    val_uv_tensor = torch.FloatTensor(X_val_uv_scaled).to(self.device)
                    val_white_tensor = torch.FloatTensor(X_val_white_scaled).to(self.device)
                    val_text_tensor = torch.FloatTensor(X_val_text_scaled).to(self.device)
                    val_logits, _, _, _ = self.model_(val_cross_tensor, val_uv_tensor, val_white_tensor, val_text_tensor)
                    val_probs = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()
                self.model_.train()

                try:
                    val_auc = roc_auc_score(y_val, val_probs)
                except ValueError:
                    val_auc = np.nan

                improved = np.isfinite(val_auc) and (val_auc > best_val_auc + 1e-6)
                if improved:
                    best_val_auc = float(val_auc)
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1

                if (epoch + 1) % 20 == 0 or epoch == 0:
                    print(
                        f"    Epoch {epoch + 1}/{self.max_iter}, Loss: {avg_loss:.4f}, "
                        f"Val AUC: {val_auc:.4f}, Best: {best_val_auc:.4f}, "
                        f"NoImprove: {epochs_without_improve}"
                    )

                if epochs_without_improve >= self.early_stopping_patience:
                    print(f"    Early stopping at epoch {epoch + 1} (patience={self.early_stopping_patience})")
                    break
            elif (epoch + 1) % 100 == 0:
                print(f"    Epoch {epoch + 1}/{self.max_iter}, Loss: {avg_loss:.4f}")

        if best_state is not None:
            self.model_.load_state_dict(best_state)
            self.best_state_dict_ = best_state
            self.best_val_auc_ = best_val_auc
            print(f"  ✅ Loaded best checkpoint by val AUC: {best_val_auc:.4f}")
        else:
            self.best_state_dict_ = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
            self.best_val_auc_ = float("nan")
        
        self.image_scalers_ = image_scalers
        print("  ✅ End-to-end training completed!")
        return self

    def _compute_gate_stats(self, g: np.ndarray) -> dict:
        valid = g[np.isfinite(g)]
        if valid.size == 0:
            return {"on_rate": np.nan, "p10": np.nan, "p50": np.nan, "p90": np.nan}
        return {
            "on_rate": float(np.mean(valid > 0.5)),
            "p10": float(np.percentile(valid, 10)),
            "p50": float(np.percentile(valid, 50)),
            "p90": float(np.percentile(valid, 90)),
        }

    def predict_proba_with_gate_stats(self, X_image_list, X_text):
        X_image_scaled_list = [scaler.transform(X_img) for scaler, X_img in zip(self.image_scalers_, X_image_list)]
        X_cross_scaled, X_uv_scaled, X_white_scaled = X_image_scaled_list
        X_text_scaled = self.text_scaler_.transform(X_text)

        X_cross_tensor = torch.FloatTensor(X_cross_scaled).to(self.device)
        X_uv_tensor = torch.FloatTensor(X_uv_scaled).to(self.device)
        X_white_tensor = torch.FloatTensor(X_white_scaled).to(self.device)
        X_text_tensor = torch.FloatTensor(X_text_scaled).to(self.device)

        self.model_.eval()
        with torch.no_grad():
            logits, g_cross, g_white, g_text = self.model_(X_cross_tensor, X_uv_tensor, X_white_tensor, X_text_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

            n = probs.shape[0]
            g_cross_np = (
                g_cross.detach().cpu().numpy().astype(np.float32)
                if g_cross is not None
                else np.full((n,), np.nan, dtype=np.float32)
            )
            g_white_np = (
                g_white.detach().cpu().numpy().astype(np.float32)
                if g_white is not None
                else np.full((n,), np.nan, dtype=np.float32)
            )
            g_text_np = g_text.detach().cpu().numpy().astype(np.float32)

        gate_stats = {
            "cross": self._compute_gate_stats(g_cross_np),
            "white": self._compute_gate_stats(g_white_np),
            "text": self._compute_gate_stats(g_text_np),
        }
        return probs, gate_stats
    
    def predict_proba(self, X_image_list, X_text):
        """Predict probabilities."""
        probs, _ = self.predict_proba_with_gate_stats(X_image_list, X_text)
        return probs
    
    def predict(self, X_image_list, X_text):
        proba = self.predict_proba(X_image_list, X_text)
        return (proba[:, 1] > 0.5).astype(int)


def train_image_text_fusion(
    image_embed_dir: Path,
    text_embed_dir: Path,
    splits_dir: Path,
    n_folds: int = 5,
    image_fusion_method: str = 'gated_scalar',
    final_fusion_method: str = 'residual_gate',
    hidden_layers: tuple = (128, 64),
    max_iter: int = 500,
    random_state: int = 42,
    gate_lambda: float = 1e-3,
    early_stopping_patience: int = 20,
    dropout: float = 0.1,
    output_dir: Path = None
):
    """Train image-text fusion model."""
    
    print("=" * 80)
    print("Image-Text Fusion MLP Classification")
    print("=" * 80)
    print(f"Image embedding directory: {image_embed_dir}")
    print(f"Text embedding directory: {text_embed_dir}")
    print(f"Splits directory: {splits_dir}")
    print(f"Number of folds: {n_folds}")
    print(f"Image fusion method: {image_fusion_method}")
    print(f"Final fusion method: {final_fusion_method}")
    print(f"Hidden layers: {hidden_layers}")
    print(f"Max iterations: {max_iter}")
    print(f"Gate lambda: {gate_lambda}")
    print(f"Early stopping patience: {early_stopping_patience}")
    print(f"Dropout: {dropout}")
    
    # Check directories
    if not image_embed_dir.exists():
        print(f"❌ Error: Image embedding directory not found: {image_embed_dir}")
        return
    if not text_embed_dir.exists():
        print(f"❌ Error: Text embedding directory not found: {text_embed_dir}")
        return
    
    # Storage for results
    all_val_metrics = []
    all_test_metrics = []
    
    # Cross-validation
    for fold_idx in range(1, n_folds + 1):
        print(f"\n{'='*80}")
        print(f"Fold {fold_idx}/{n_folds}")
        print(f"{'='*80}")
        
        # Load fold data
        try:
            train_pids, y_train, valid_pids, y_val, test_pids, y_test = load_fold_data(
                splits_dir, fold_idx
            )
        except Exception as e:
            print(f"❌ Error loading fold {fold_idx}: {e}")
            continue
        
        print(f"\n📊 Data sizes:")
        print(f"  Train: {len(train_pids)} samples")
        print(f"  Valid: {len(valid_pids)} samples")
        print(f"  Test:  {len(test_pids)} samples")
        
        # Load embeddings
        print(f"\n📥 Loading embeddings...")
        train_img_embs, train_img_missing = load_image_embeddings(
            image_embed_dir, train_pids, IMAGE_TYPES, return_separate=True
        )
        valid_img_embs, valid_img_missing = load_image_embeddings(
            image_embed_dir, valid_pids, IMAGE_TYPES, return_separate=True
        )
        test_img_embs, test_img_missing = load_image_embeddings(
            image_embed_dir, test_pids, IMAGE_TYPES, return_separate=True
        )
        
        train_text_embs, train_text_missing = load_text_embeddings(text_embed_dir, train_pids)
        valid_text_embs, valid_text_missing = load_text_embeddings(text_embed_dir, valid_pids)
        test_text_embs, test_text_missing = load_text_embeddings(text_embed_dir, test_pids)
        
        # Filter out missing embeddings
        train_data = [
            (pid, img_embs, text_emb, label)
            for pid, img_embs, text_emb, label in zip(train_pids, train_img_embs, train_text_embs, y_train)
            if img_embs is not None and text_emb is not None
        ]
        valid_data = [
            (pid, img_embs, text_emb, label)
            for pid, img_embs, text_emb, label in zip(valid_pids, valid_img_embs, valid_text_embs, y_val)
            if img_embs is not None and text_emb is not None
        ]
        test_data = [
            (pid, img_embs, text_emb, label)
            for pid, img_embs, text_emb, label in zip(test_pids, test_img_embs, test_text_embs, y_test)
            if img_embs is not None and text_emb is not None
        ]
        
        if len(train_data) == 0:
            print(f"❌ No valid training data!")
            continue
        
        # Separate image and text embeddings
        X_train_img_list = [np.array([embs[i] for _, embs, _, _ in train_data]) for i in range(len(IMAGE_TYPES))]
        X_train_text = np.array([text_emb for _, _, text_emb, _ in train_data])
        y_train_clean = np.array([label for _, _, _, label in train_data])
        
        X_val_img_list = [np.array([embs[i] for _, embs, _, _ in valid_data]) for i in range(len(IMAGE_TYPES))]
        X_val_text = np.array([text_emb for _, _, text_emb, _ in valid_data])
        y_val_clean = np.array([label for _, _, _, label in valid_data])
        
        X_test_img_list = [np.array([embs[i] for _, embs, _, _ in test_data]) for i in range(len(IMAGE_TYPES))]
        X_test_text = np.array([text_emb for _, _, text_emb, _ in test_data])
        y_test_clean = np.array([label for _, _, _, label in test_data])
        
        print(f"  ✅ Loaded embeddings:")
        print(f"     Train: {len(X_train_text)}/{len(train_pids)}")
        print(f"     Valid: {len(X_val_text)}/{len(valid_pids)}")
        print(f"     Test:  {len(X_test_text)}/{len(test_pids)}")
        
        # Validate and clean data (check for NaN, Inf, and extreme values)
        print(f"\n🔍 Validating embedding data...")
        
        # Check and fix text embeddings
        for name, X_text in [("Train text", X_train_text), ("Valid text", X_val_text), ("Test text", X_test_text)]:
            nan_count = np.isnan(X_text).sum()
            inf_count = np.isinf(X_text).sum()
            if nan_count > 0 or inf_count > 0:
                print(f"  ⚠️  Found NaN/Inf in {name}: NaN={nan_count}, Inf={inf_count}")
                # Replace NaN and Inf with 0 (consistent with mlp_qwen.py)
                X_text[:] = np.nan_to_num(X_text, nan=0.0, posinf=0.0, neginf=0.0)
                print(f"  ✅ Replaced NaN/Inf with 0")
        
        # Check and fix image embeddings
        for name, X_img_list in [("Train image", X_train_img_list), ("Valid image", X_val_img_list), ("Test image", X_test_img_list)]:
            for i, X_img in enumerate(X_img_list):
                nan_count = np.isnan(X_img).sum()
                inf_count = np.isinf(X_img).sum()
                if nan_count > 0 or inf_count > 0:
                    print(f"  ⚠️  Found NaN/Inf in {name} (modality {i}): NaN={nan_count}, Inf={inf_count}")
                    X_img[:] = np.nan_to_num(X_img, nan=0.0, posinf=0.0, neginf=0.0)
                    print(f"  ✅ Replaced NaN/Inf with 0")
        
        # Clip extreme values to prevent overflow (consistent with mlp_qwen.py)
        max_abs_value = 1e6
        for name, X_text in [("Train text", X_train_text), ("Valid text", X_val_text), ("Test text", X_test_text)]:
            max_val = np.abs(X_text).max()
            if max_val > max_abs_value:
                print(f"  ⚠️  Found extreme values in {name} (> {max_abs_value:.0e}), clipping...")
                X_text[:] = np.clip(X_text, -max_abs_value, max_abs_value)
                print(f"  ✅ Clipped extreme values")
        
        for name, X_img_list in [("Train image", X_train_img_list), ("Valid image", X_val_img_list), ("Test image", X_test_img_list)]:
            for i, X_img in enumerate(X_img_list):
                max_val = np.abs(X_img).max()
                if max_val > max_abs_value:
                    print(f"  ⚠️  Found extreme values in {name} (modality {i}) (> {max_abs_value:.0e}), clipping...")
                    X_img[:] = np.clip(X_img, -max_abs_value, max_abs_value)
                    print(f"  ✅ Clipped extreme values")
        
        # Ensure float32 dtype
        X_train_text = X_train_text.astype(np.float32)
        X_val_text = X_val_text.astype(np.float32)
        X_test_text = X_test_text.astype(np.float32)
        X_train_img_list = [X.astype(np.float32) for X in X_train_img_list]
        X_val_img_list = [X.astype(np.float32) for X in X_val_img_list]
        X_test_img_list = [X.astype(np.float32) for X in X_test_img_list]
        
        # Train model
        print(f"\n🔬 Training Image-Text Fusion model...")
        model = ImageTextFusionClassifier(
            image_fusion_method=image_fusion_method,
            final_fusion_method=final_fusion_method,
            hidden_layers=hidden_layers,
            max_iter=max_iter,
            random_state=random_state,
            gate_lambda=gate_lambda,
            early_stopping_patience=early_stopping_patience,
            dropout=dropout
        )
        model.fit(
            X_train_img_list, X_train_text, y_train_clean,
            X_val_image_list=X_val_img_list, X_val_text=X_val_text, y_val=y_val_clean
        )
        if output_dir and model.best_state_dict_ is not None:
            ckpt_dir = output_dir / "best_checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"fold{fold_idx}_best_model.pt"
            torch.save(
                {
                    "fold": fold_idx,
                    "best_val_auc": float(model.best_val_auc_),
                    "state_dict": model.best_state_dict_,
                },
                ckpt_path,
            )
            print(f"  💾 Saved best fold checkpoint: {ckpt_path}")
        
        # Predict on validation set (+ gate usage stats)
        y_val_pred = model.predict(X_val_img_list, X_val_text)
        y_val_probs_full, val_gate_stats = model.predict_proba_with_gate_stats(X_val_img_list, X_val_text)
        y_val_proba = y_val_probs_full[:, 1]
        val_metrics = evaluate_model(y_val_clean, y_val_pred, y_val_proba)
        val_metrics["cross_on_rate"] = val_gate_stats["cross"]["on_rate"]
        val_metrics["white_on_rate"] = val_gate_stats["white"]["on_rate"]
        val_metrics["text_on_rate"] = val_gate_stats["text"]["on_rate"]
        val_metrics["cross_p50"] = val_gate_stats["cross"]["p50"]
        val_metrics["white_p50"] = val_gate_stats["white"]["p50"]
        val_metrics["text_p50"] = val_gate_stats["text"]["p50"]
        print_metrics(val_metrics, "Validation")
        all_val_metrics.append(val_metrics)
        
        # Predict on test set (+ gate usage stats)
        y_test_pred = model.predict(X_test_img_list, X_test_text)
        y_test_probs_full, test_gate_stats = model.predict_proba_with_gate_stats(X_test_img_list, X_test_text)
        y_test_proba = y_test_probs_full[:, 1]
        test_metrics = evaluate_model(y_test_clean, y_test_pred, y_test_proba)
        test_metrics["cross_on_rate"] = test_gate_stats["cross"]["on_rate"]
        test_metrics["white_on_rate"] = test_gate_stats["white"]["on_rate"]
        test_metrics["text_on_rate"] = test_gate_stats["text"]["on_rate"]
        test_metrics["cross_p50"] = test_gate_stats["cross"]["p50"]
        test_metrics["white_p50"] = test_gate_stats["white"]["p50"]
        test_metrics["text_p50"] = test_gate_stats["text"]["p50"]
        print_metrics(test_metrics, "Test")
        all_test_metrics.append(test_metrics)
    
    # Summary
    print(f"\n{'='*80}")
    print("Cross-Validation Summary")
    print(f"{'='*80}")
    
    if len(all_val_metrics) > 0:
        print("\n📊 Average Validation Metrics (across folds):")
        avg_val = {
            'accuracy': np.mean([m['accuracy'] for m in all_val_metrics]),
            'precision': np.mean([m['precision'] for m in all_val_metrics]),
            'recall': np.mean([m['recall'] for m in all_val_metrics]),
            'f1': np.mean([m['f1'] for m in all_val_metrics]),
            'auc': np.nanmean([m.get('auc', np.nan) for m in all_val_metrics])
        }
        std_val = {
            'accuracy': np.std([m['accuracy'] for m in all_val_metrics]),
            'precision': np.std([m['precision'] for m in all_val_metrics]),
            'recall': np.std([m['recall'] for m in all_val_metrics]),
            'f1': np.std([m['f1'] for m in all_val_metrics]),
            'auc': np.nanstd([m.get('auc', np.nan) for m in all_val_metrics])
        }
        print(f"  Accuracy:  {avg_val['accuracy']:.4f} ± {std_val['accuracy']:.4f}")
        print(f"  Precision: {avg_val['precision']:.4f} ± {std_val['precision']:.4f}")
        print(f"  Recall:   {avg_val['recall']:.4f} ± {std_val['recall']:.4f}")
        print(f"  F1-Score: {avg_val['f1']:.4f} ± {std_val['f1']:.4f}")
        if not np.isnan(avg_val['auc']):
            print(f"  AUC-ROC:   {avg_val['auc']:.4f} ± {std_val['auc']:.4f}")
    
    if len(all_test_metrics) > 0:
        print("\n📊 Average Test Metrics (across folds):")
        avg_test = {
            'accuracy': np.mean([m['accuracy'] for m in all_test_metrics]),
            'precision': np.mean([m['precision'] for m in all_test_metrics]),
            'recall': np.mean([m['recall'] for m in all_test_metrics]),
            'f1': np.mean([m['f1'] for m in all_test_metrics]),
            'auc': np.nanmean([m.get('auc', np.nan) for m in all_test_metrics])
        }
        std_test = {
            'accuracy': np.std([m['accuracy'] for m in all_test_metrics]),
            'precision': np.std([m['precision'] for m in all_test_metrics]),
            'recall': np.std([m['recall'] for m in all_test_metrics]),
            'f1': np.std([m['f1'] for m in all_test_metrics]),
            'auc': np.nanstd([m.get('auc', np.nan) for m in all_test_metrics])
        }
        print(f"  Accuracy:  {avg_test['accuracy']:.4f} ± {std_test['accuracy']:.4f}")
        print(f"  Precision: {avg_test['precision']:.4f} ± {std_test['precision']:.4f}")
        print(f"  Recall:   {avg_test['recall']:.4f} ± {std_test['recall']:.4f}")
        print(f"  F1-Score: {avg_test['f1']:.4f} ± {std_test['f1']:.4f}")
        if not np.isnan(avg_test['auc']):
            print(f"  AUC-ROC:   {avg_test['auc']:.4f} ± {std_test['auc']:.4f}")
    
    # Save results
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create model name
        text_dir_name = Path(text_embed_dir).name
        model_name = f"ours_img_{image_fusion_method}_text_{text_dir_name}_mlp"
        
        # Save detailed results (only core metrics)
        if len(all_test_metrics) > 0:
            results_df = pd.DataFrame({
                'model_name': [model_name] * len(all_test_metrics),
                'fold': list(range(1, len(all_test_metrics) + 1)),
                'val_accuracy': [m['accuracy'] for m in all_val_metrics],
                'val_precision': [m['precision'] for m in all_val_metrics],
                'val_recall': [m['recall'] for m in all_val_metrics],
                'val_f1': [m['f1'] for m in all_val_metrics],
                'val_auc': [m.get('auc', np.nan) for m in all_val_metrics],
                'test_accuracy': [m['accuracy'] for m in all_test_metrics],
                'test_precision': [m['precision'] for m in all_test_metrics],
                'test_recall': [m['recall'] for m in all_test_metrics],
                'test_f1': [m['f1'] for m in all_test_metrics],
                'test_auc': [m.get('auc', np.nan) for m in all_test_metrics],
            })
            results_file = output_dir / "detailed_results.csv"
            if results_file.exists():
                try:
                    existing_df = pd.read_csv(results_file)
                    results_df = pd.concat([existing_df, results_df], ignore_index=True)
                except Exception as e:
                    print(f"Warning: Could not read existing detailed results file: {e}")
            results_df.to_csv(results_file, index=False)
            print(f"💾 Detailed per-fold results saved to: {results_file}")
        
        # Save summary results (only core metrics)
        if len(all_test_metrics) > 0:
            test_results_row = {
                'level1_binary_screening': model_name,
                'accuracy': f"{avg_test['accuracy']:.4f} ({std_test['accuracy']:.4f})",
                'precision': f"{avg_test['precision']:.4f} ({std_test['precision']:.4f})",
                'recall': f"{avg_test['recall']:.4f} ({std_test['recall']:.4f})",
                'f1': f"{avg_test['f1']:.4f} ({std_test['f1']:.4f})",
                'auc': f"{avg_test['auc']:.4f} ({std_test['auc']:.4f})" if not np.isnan(avg_test['auc']) else "nan (nan)",
            }
            
            test_file = output_dir / "ours_embedding_results_table_test.csv"
            test_df = pd.DataFrame([test_results_row])
            if test_file.exists():
                try:
                    existing_test_df = pd.read_csv(test_file)
                    existing_test_df.columns = existing_test_df.columns.str.strip()
                    if 'level1_binary_screening' in existing_test_df.columns:
                        if model_name in existing_test_df['level1_binary_screening'].values:
                            idx = existing_test_df[existing_test_df['level1_binary_screening'] == model_name].index[0]
                            existing_test_df.loc[idx] = test_results_row
                            test_df = existing_test_df
                        else:
                            test_df = pd.concat([existing_test_df, test_df], ignore_index=True)
                except Exception as e:
                    print(f"Warning: Could not read existing test results file: {e}")
            test_df.to_csv(test_file, index=False)
            print(f"💾 Test results saved to: {test_file}")


def main():
    parser = argparse.ArgumentParser(description="Train Image-Text Fusion MLP")
    parser.add_argument("--image-embed-dir", type=str, required=True, help="Directory containing image .npy files")
    parser.add_argument("--text-embed-dir", type=str, required=True, help="Directory containing text .npy files")
    parser.add_argument("--splits-dir", type=str, required=True, help="Directory containing fold splits")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--image-fusion-method", type=str, default='uv_addon_cross_white',
                        choices=['uv_only', 'uv_addon_cross', 'uv_addon_white', 'uv_addon_cross_white'],
                        help="UV-anchor add-on image mode")
    parser.add_argument("--final-fusion-method", type=str, default='residual_gate',
                        choices=['residual_gate'],
                        help="Final fusion method (fixed to residual_gate in this script)")
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=[128, 64], help="MLP hidden layer sizes")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum iterations for MLP")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    parser.add_argument("--gate-lambda", type=float, default=1e-3, help="Gate sparsity regularization weight")
    parser.add_argument("--early-stopping-patience", type=int, default=20, help="Early stopping patience on val AUC")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout for projector/classifier")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save results")
    
    args = parser.parse_args()
    
    # Get project root
    # File is at: script/exp4-fusion/ours/mlp_image_text_fusion.py
    # Need to go up 4 levels to reach project root
    project_root = Path(__file__).parent.parent.parent.parent
    
    # Setup paths
    image_embed_dir = Path(args.image_embed_dir)
    if not image_embed_dir.is_absolute():
        image_embed_dir = project_root / image_embed_dir
    
    text_embed_dir = Path(args.text_embed_dir)
    if not text_embed_dir.is_absolute():
        text_embed_dir = project_root / text_embed_dir
    
    splits_dir = Path(args.splits_dir)
    if not splits_dir.is_absolute():
        splits_dir = project_root / splits_dir
    
    # Setup output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = project_root / output_dir
    else:
        exp_base = project_root / "script" / "exp4-fusion" / "ours" / "results"
        exp_base.mkdir(parents=True, exist_ok=True)
        
        # Check for batch timestamp file (created by SLURM script)
        batch_timestamp_file = exp_base / ".current_batch_timestamp"
        if batch_timestamp_file.exists():
            try:
                with open(batch_timestamp_file, 'r') as f:
                    batch_timestamp = f.read().strip()
                if batch_timestamp:
                    output_dir = exp_base / batch_timestamp
                    output_dir.mkdir(parents=True, exist_ok=True)
                    print(f"📁 Using batch timestamp directory: {output_dir}")
                else:
                    raise ValueError("Empty timestamp")
            except Exception as e:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_dir = exp_base / timestamp
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"📁 Creating new output directory: {output_dir}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = exp_base / timestamp
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"📁 Creating new output directory: {output_dir}")
    
    # Train model
    train_image_text_fusion(
        image_embed_dir=image_embed_dir,
        text_embed_dir=text_embed_dir,
        splits_dir=splits_dir,
        n_folds=args.n_folds,
        image_fusion_method=args.image_fusion_method,
        final_fusion_method=args.final_fusion_method,
        hidden_layers=tuple(args.hidden_layers),
        max_iter=args.max_iter,
        random_state=args.random_state,
        gate_lambda=args.gate_lambda,
        early_stopping_patience=args.early_stopping_patience,
        dropout=args.dropout,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()

