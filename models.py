"""
Machine learning models for soil contamination prediction.
"""

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.base import BaseEstimator, RegressorMixin
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')


class PLSRModel:
    """
    Partial Least Squares Regression with automatic component selection.
    """
    
    def __init__(self, max_components=20, cv_folds=5):
        self.max_components = max_components
        self.cv_folds = cv_folds
        self.best_n_components_ = None
        self.model_ = None
    
    def fit(self, X, y):
        """
        Fit PLSR model with optimal number of components.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        n_samples, n_features = X.shape
        max_comp = min(self.max_components, n_features, n_samples - 1)
        
        # Cross-validation to select optimal components
        from sklearn.model_selection import cross_val_score, KFold
        
        best_score = -np.inf
        best_n = 1
        
        for n_comp in range(1, max_comp + 1):
            pls = PLSRegression(n_components=n_comp)
            scores = cross_val_score(pls, X, y, cv=min(self.cv_folds, n_samples),
                                     scoring='r2')
            mean_score = np.mean(scores)
            
            if mean_score > best_score:
                best_score = mean_score
                best_n = n_comp
        
        self.best_n_components_ = best_n
        self.model_ = PLSRegression(n_components=best_n)
        self.model_.fit(X, y)
        
        return self
    
    def predict(self, X):
        """
        Predict target values.
        """
        if self.model_ is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X = np.asarray(X)
        return self.model_.predict(X).ravel()
    
    def get_coefficients(self):
        """Return model coefficients."""
        if self.model_ is None:
            return None
        return self.model_.coef_.ravel()
    
    def get_vip_scores(self):
        """Calculate VIP scores for interpretation."""
        if self.model_ is None:
            return None
        
        W = self.model_.x_weights_
        Q = self.model_.y_loadings_
        R = self.model_.x_scores_
        
        SS = np.sum((R ** 2) * (Q ** 2), axis=0)
        n_features = W.shape[0]
        
        vips = np.zeros(n_features)
        for j in range(n_features):
            vips[j] = np.sqrt(
                n_features * np.sum((W[j, :] ** 2) * SS) / np.sum(SS)
            )
        
        return vips


class RandomForestModel:
    """
    Random Forest Regressor with hyperparameter tuning.
    """
    
    def __init__(self, n_estimators=100, max_depth=None, 
                 min_samples_split=2, min_samples_leaf=1,
                 tune_hyperparameters=True, cv_folds=5, n_iter=20):
        self.base_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf,
            'random_state': 42,
            'n_jobs': -1
        }
        self.tune_hyperparameters = tune_hyperparameters
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.model_ = None
        self.best_params_ = None
    
    def fit(self, X, y):
        """
        Fit Random Forest model.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        if self.tune_hyperparameters:
            # Define hyperparameter grid
            param_grid = {
                'n_estimators': [50, 100, 200, 500],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }
            
            # Use RandomizedSearchCV for efficiency
            rf = RandomForestRegressor(random_state=42, n_jobs=-1)
            self.search_ = RandomizedSearchCV(
                rf, param_grid, n_iter=self.n_iter, 
                cv=min(self.cv_folds, X.shape[0]),
                scoring='r2', random_state=42, n_jobs=-1
            )
            self.search_.fit(X, y)
            
            self.best_params_ = self.search_.best_params_
            self.model_ = self.search_.best_estimator_
        else:
            self.model_ = RandomForestRegressor(**self.base_params)
            self.model_.fit(X, y)
        
        return self
    
    def predict(self, X):
        """Predict target values."""
        if self.model_ is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X = np.asarray(X)
        return self.model_.predict(X).ravel()
    
    def get_feature_importances(self):
        """Return feature importances."""
        if self.model_ is None:
            return None
        return self.model_.feature_importances_
    
    def get_best_params(self):
        """Return best hyperparameters."""
        return self.best_params_


class XGBoostModel:
    """
    XGBoost Regressor with hyperparameter tuning.
    """
    
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1,
                 subsample=0.8, colsample_bytree=0.8,
                 tune_hyperparameters=True, cv_folds=5, n_iter=20):
        self.base_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }
        self.tune_hyperparameters = tune_hyperparameters
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.model_ = None
        self.best_params_ = None
    
    def fit(self, X, y):
        """
        Fit XGBoost model.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        if self.tune_hyperparameters:
            # Define hyperparameter grid
            param_grid = {
                'n_estimators': [100, 200, 500],
                'max_depth': [3, 6, 9, 12],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'gamma': [0, 0.1, 0.2],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 1.5, 2]
            }
            
            xgb_model = xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=-1)
            self.search_ = RandomizedSearchCV(
                xgb_model, param_grid, n_iter=self.n_iter,
                cv=min(self.cv_folds, X.shape[0]),
                scoring='r2', random_state=42, n_jobs=-1
            )
            self.search_.fit(X, y)
            
            self.best_params_ = self.search_.best_params_
            self.model_ = self.search_.best_estimator_
        else:
            self.model_ = xgb.XGBRegressor(**self.base_params)
            self.model_.fit(X, y)
        
        return self
    
    def predict(self, X):
        """Predict target values."""
        if self.model_ is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X = np.asarray(X)
        return self.model_.predict(X).ravel()
    
    def get_feature_importances(self):
        """Return feature importances."""
        if self.model_ is None:
            return None
        return self.model_.feature_importances_
    
    def get_best_params(self):
        """Return best hyperparameters."""
        return self.best_params_


class BPNNModel(BaseEstimator, RegressorMixin):
    """
    Back Propagation Neural Network using PyTorch.
    """
    
    def __init__(self, hidden_layers=[64, 32, 16], epochs=100,
                 learning_rate=0.001, batch_size=32, patience=10,
                 device='cpu'):
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.patience = patience
        self.device = device
        self.model_ = None
        self.history_ = None
    
    class _Net(nn.Module):
        def __init__(self, input_dim, hidden_layers, output_dim=1):
            super().__init__()
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_layers:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.Dropout(0.2))
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, output_dim))
            self.network = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.network(x)
    
    def fit(self, X, y):
        """
        Fit BPNN model.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        
        # Create data loaders
        dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Initialize model
        self.model_ = self._Net(X.shape[1], self.hidden_layers).to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        # Training loop
        self.history_ = {'train_loss': [], 'val_loss': []}
        best_val_loss = np.inf
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Training
            self.model_.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model_(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * batch_X.size(0)
            
            train_loss /= len(train_dataset)
            self.history_['train_loss'].append(train_loss)
            
            # Validation
            self.model_.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model_(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_X.size(0)
            
            val_loss /= len(val_dataset)
            self.history_['val_loss'].append(val_loss)
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break
        
        return self
    
    def predict(self, X):
        """Predict target values."""
        if self.model_ is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X).to(self.device)
            predictions = self.model_(X_tensor).cpu().numpy()
        
        return predictions.ravel()
    
    def get_history(self):
        """Return training history."""
        return self.history_


class ModelEnsemble:
    """
    Ensemble of multiple models with optional fusion.
    """
    
    def __init__(self, models, fusion_method='average'):
        """
        Parameters:
        -----------
        models : dict
            Dictionary of model name to model instance
        fusion_method : str
            'average', 'weighted', 'gra', 'stacking'
        """
        self.models = models
        self.fusion_method = fusion_method
        self.weights_ = None
        self.stacking_model_ = None
    
    def fit(self, X, y):
        """
        Fit all models in ensemble.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        # Fit individual models
        for name, model in self.models.items():
            print(f"Fitting {name}...")
            model.fit(X, y)
        
        # For stacking, train meta-model
        if self.fusion_method == 'stacking':
            # Generate predictions from base models using cross-validation
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            
            meta_features = np.zeros((X.shape[0], len(self.models)))
            
            for train_idx, val_idx in kf.split(X):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train = y[train_idx]
                
                for i, (name, model) in enumerate(self.models.items()):
                    model_copy = model.__class__(**model.__dict__)
                    model_copy.fit(X_train, y_train)
                    meta_features[val_idx, i] = model_copy.predict(X_val)
            
            # Train meta-model (Random Forest)
            self.stacking_model_ = RandomForestRegressor(n_estimators=100, random_state=42)
            self.stacking_model_.fit(meta_features, y)
        
        elif self.fusion_method == 'weighted':
            # Compute weights based on validation performance
            self.weights_ = self._compute_weights(X, y)
        
        return self
    
    def _compute_weights(self, X, y):
        """Compute optimal weights for weighted averaging."""
        from sklearn.model_selection import cross_val_score
        
        weights = []
        for name, model in self.models.items():
            scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            weights.append(np.mean(scores))
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        
        return weights
    
    def predict(self, X):
        """
        Predict using ensemble.
        """
        X = np.asarray(X)
        
        # Get predictions from all models
        predictions = []
        for name, model in self.models.items():
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.column_stack(predictions)
        
        # Fuse predictions
        if self.fusion_method == 'average':
            return np.mean(predictions, axis=1)
        
        elif self.fusion_method == 'weighted':
            if self.weights_ is None:
                return np.mean(predictions, axis=1)
            return np.dot(predictions, self.weights_)
        
        elif self.fusion_method == 'gra':
            from src.data_fusion import GrangerRamanathanAveraging
            gra = GrangerRamanathanAveraging()
            return gra.fuse([predictions[:, i] for i in range(predictions.shape[1])])
        
        elif self.fusion_method == 'stacking':
            if self.stacking_model_ is None:
                raise ValueError("Stacking model not fitted. Call fit() first.")
            return self.stacking_model_.predict(predictions)
        
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
    
    def get_model(self, name):
        """Return a specific model by name."""
        return self.models.get(name)