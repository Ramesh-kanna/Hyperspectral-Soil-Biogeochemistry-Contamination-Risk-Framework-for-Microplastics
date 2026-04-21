"""
Feature selection module implementing CARS, VIP, and Boruta algorithms.
"""

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')


class CARSFeatureSelector:
    """
    Competitive Adaptive Reweighted Sampling (CARS) for feature selection.
    
    This algorithm selects optimal variables by iterative sampling based on
    PLS regression coefficients.
    """
    
    def __init__(self, n_iter=50, cv_folds=5, ratio=0.9, method='pls'):
        """
        Parameters:
        -----------
        n_iter : int
            Number of iterations
        cv_folds : int
            Number of cross-validation folds
        ratio : float
            Exponential decay function ratio
        method : str
            'pls' or 'rf' for regression method
        """
        self.n_iter = n_iter
        self.cv_folds = cv_folds
        self.ratio = ratio
        self.method = method
        self.selected_features_ = None
        self.feature_importances_ = None
    
    def fit(self, X, y):
        """
        Fit CARS feature selector.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix (samples x features)
        y : np.ndarray
            Target vector
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        n_samples, n_features = X.shape
        
        # Initialize sampling rate
        sample_rates = np.zeros(self.n_iter)
        for i in range(self.n_iter):
            sample_rates[i] = self.ratio ** i
        
        # Store results for each iteration
        best_rmscv = np.inf
        best_subset = None
        rmscv_history = []
        subset_sizes = []
        
        for iter_idx in range(self.n_iter):
            # Randomly sample calibration samples
            n_cal = int(0.8 * n_samples)
            cal_indices = np.random.choice(n_samples, n_cal, replace=False)
            val_indices = np.setdiff1d(np.arange(n_samples), cal_indices)
            
            X_cal = X[cal_indices]
            y_cal = y[cal_indices]
            X_val = X[val_indices]
            y_val = y[val_indices]
            
            # Build PLS model
            if self.method == 'pls':
                n_comp = min(10, n_features, len(np.unique(y_cal)) - 1)
                n_comp = max(1, n_comp)
                model = PLSRegression(n_components=n_comp)
                model.fit(X_cal, y_cal)
                coefs = np.abs(model.coef_.ravel())
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_cal, y_cal)
                coefs = model.feature_importances_
            
            # Calculate RMSECV
            if iter_idx == 0:
                rmscv_history.append(np.std(y_val))
            else:
                y_pred = model.predict(X_val)
                rmscv = np.sqrt(np.mean((y_val - y_pred) ** 2))
                rmscv_history.append(rmscv)
                
                if rmscv < best_rmscv:
                    best_rmscv = rmscv
                    best_subset = np.where(self.selected_mask_)[0]
            
            # Adaptive reweighted sampling
            weights = coefs / np.sum(coefs)
            
            # Determine number of variables to keep
            keep_ratio = sample_rates[iter_idx]
            n_keep = max(2, int(n_features * keep_ratio))
            
            # Sample variables based on weights
            selected_indices = np.random.choice(
                n_features, 
                size=n_keep, 
                replace=False, 
                p=weights
            )
            
            # Create mask for selected features
            self.selected_mask_ = np.zeros(n_features, dtype=bool)
            self.selected_mask_[selected_indices] = True
            
            # Update X for next iteration
            X = X[:, self.selected_mask_]
            n_features = X.shape[1]
            
            if n_features <= 2:
                break
        
        self.selected_features_ = best_subset if best_subset is not None else selected_indices
        self.feature_importances_ = self._calculate_importances(X, y)
        
        return self
    
    def _calculate_importances(self, X, y):
        """Calculate feature importances for selected features."""
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        return rf.feature_importances_
    
    def transform(self, X):
        """Transform data to selected features."""
        X = np.asarray(X)
        if self.selected_features_ is not None:
            return X[:, self.selected_features_]
        return X
    
    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
    
    def get_support_indices(self):
        """Return indices of selected features."""
        return self.selected_features_


class VIPSelector:
    """
    Variable Importance in Projection (VIP) for PLS models.
    """
    
    def __init__(self, n_components=10, threshold=0.8):
        self.n_components = n_components
        self.threshold = threshold
        self.vip_scores_ = None
        self.selected_features_ = None
    
    def fit(self, X, y):
        """
        Calculate VIP scores and select features.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        n_features = X.shape[1]
        
        # Fit PLS model
        n_comp = min(self.n_components, n_features, len(np.unique(y)) - 1)
        n_comp = max(1, n_comp)
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X, y)
        
        # Calculate VIP scores
        W = pls.x_weights_  # Loading weights
        Q = pls.y_loadings_  # Y loadings
        R = pls.x_scores_  # X scores
        
        # Calculate explained sum of squares
        SS = np.sum((R ** 2) * (Q ** 2), axis=0)
        
        # VIP calculation
        vips = np.zeros(n_features)
        for j in range(n_features):
            vips[j] = np.sqrt(
                n_features * np.sum((W[j, :] ** 2) * SS) / np.sum(SS)
            )
        
        self.vip_scores_ = vips
        
        # Select features with VIP > threshold
        threshold_value = np.percentile(vips, self.threshold * 100)
        self.selected_features_ = np.where(vips > threshold_value)[0]
        
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        if self.selected_features_ is not None:
            return X[:, self.selected_features_]
        return X
    
    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
    
    def get_support_indices(self):
        return self.selected_features_


class BorutaFeatureSelector:
    """
    Boruta algorithm for feature selection using Random Forest.
    """
    
    def __init__(self, n_estimators=500, max_iter=100, random_state=42):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.random_state = random_state
        self.selected_features_ = None
        self.feature_ranks_ = None
    
    def fit(self, X, y):
        """
        Apply Boruta algorithm to select features.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        n_samples, n_features = X.shape
        
        # Create shadow features
        np.random.seed(self.random_state)
        X_shadow = np.random.permutation(X.ravel()).reshape(X.shape)
        X_expanded = np.hstack([X, X_shadow])
        
        # Initial feature importances
        rf = RandomForestRegressor(n_estimators=self.n_estimators, 
                                   random_state=self.random_state,
                                   n_jobs=-1)
        rf.fit(X_expanded, y)
        importances = rf.feature_importances_
        
        # Split original and shadow importances
        orig_importances = importances[:n_features]
        shadow_importances = importances[n_features:]
        
        # Calculate hit count
        hit_count = np.zeros(n_features)
        
        for iteration in range(self.max_iter):
            # Find maximum shadow importance
            max_shadow = np.max(shadow_importances)
            
            # Count hits where original importance > max shadow
            hit_count += (orig_importances > max_shadow).astype(int)
            
            # Early stopping if all features are confirmed or rejected
            if np.sum(hit_count == 0) == 0 and np.sum(hit_count == self.max_iter) == n_features:
                break
        
        # Determine feature selection
        self.selected_features_ = np.where(hit_count > self.max_iter / 2)[0]
        self.feature_ranks_ = hit_count
        
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        if self.selected_features_ is not None:
            return X[:, self.selected_features_]
        return X
    
    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
    
    def get_support_indices(self):
        return self.selected_features_