"""
Data fusion module implementing SC, OPA-PCC, and GRA strategies.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class SimpleConcatenation:
    """
    Simple Concatenation (SC) fusion: horizontally concatenate all spectral data.
    """
    
    def __init__(self, standardize=True):
        self.standardize = standardize
        self.scaler = StandardScaler() if standardize else None
    
    def fuse(self, data_blocks, block_names=None):
        """
        Fuse multiple data blocks by concatenation.
        
        Parameters:
        -----------
        data_blocks : list of np.ndarray
            List of spectral data blocks (each samples x features)
        block_names : list of str, optional
            Names for each data block
        
        Returns:
        --------
        np.ndarray: Fused data matrix
        """
        if len(data_blocks) == 0:
            raise ValueError("No data blocks provided")
        
        # Ensure all blocks have same number of samples
        n_samples = data_blocks[0].shape[0]
        for block in data_blocks:
            if block.shape[0] != n_samples:
                raise ValueError(f"Inconsistent sample counts: {n_samples} vs {block.shape[0]}")
        
        # Concatenate along feature axis
        fused_data = np.hstack(data_blocks)
        
        # Standardize if requested
        if self.standardize and self.scaler is not None:
            fused_data = self.scaler.fit_transform(fused_data)
        
        # Store metadata
        self.n_blocks = len(data_blocks)
        self.feature_indices_ = []
        start_idx = 0
        for i, block in enumerate(data_blocks):
            end_idx = start_idx + block.shape[1]
            self.feature_indices_.append((start_idx, end_idx))
            start_idx = end_idx
        
        return fused_data


class OPAPCCFusion:
    """
    Outer Product Analysis with Pearson Correlation (OPA-PCC) fusion.
    
    This method creates interaction features between blocks using outer product
    of selected latent variables, followed by correlation-based dimensionality
    reduction.
    """
    
    def __init__(self, n_components=10, pcc_threshold=0.95, use_pca=True):
        """
        Parameters:
        -----------
        n_components : int
            Number of latent components to extract from each block
        pcc_threshold : float
            Threshold for Pearson correlation to prune redundant features
        use_pca : bool
            Whether to use PCA for dimensionality reduction before OPA
        """
        self.n_components = n_components
        self.pcc_threshold = pcc_threshold
        self.use_pca = use_pca
        self.pca_models = []
        self.selected_feature_indices_ = None
    
    def fuse(self, data_blocks, block_names=None):
        """
        Fuse data blocks using OPA-PCC strategy.
        """
        n_samples = data_blocks[0].shape[0]
        
        # Step 1: Extract latent components from each block
        latent_components = []
        
        for block in data_blocks:
            if self.use_pca:
                # Apply PCA to reduce dimensionality
                pca = PCA(n_components=min(self.n_components, block.shape[1]))
                latent = pca.fit_transform(block)
                self.pca_models.append(pca)
            else:
                # Use block directly (but may be high-dimensional)
                latent = block
            
            latent_components.append(latent)
        
        # Step 2: Compute outer product between blocks
        # For computational efficiency, we use selected blocks only
        interaction_features = []
        
        for i in range(len(latent_components)):
            for j in range(i + 1, len(latent_components)):
                # Compute outer product for each sample
                for sample_idx in range(n_samples):
                    outer = np.outer(latent_components[i][sample_idx], 
                                     latent_components[j][sample_idx]).ravel()
                    if sample_idx == 0:
                        block_interaction = np.zeros((n_samples, len(outer)))
                    block_interaction[sample_idx] = outer
                interaction_features.append(block_interaction)
        
        # Concatenate all interaction features
        if len(interaction_features) > 0:
            fused_data = np.hstack(interaction_features)
        else:
            # If only one block, use latent components directly
            fused_data = np.hstack(latent_components)
        
        # Step 3: Correlation-based feature pruning
        fused_data = self._prune_by_correlation(fused_data)
        
        return fused_data
    
    def _prune_by_correlation(self, data):
        """
        Remove highly correlated features (PCC > threshold).
        """
        n_features = data.shape[1]
        keep_features = [True] * n_features
        
        for i in range(n_features):
            if not keep_features[i]:
                continue
            for j in range(i + 1, n_features):
                if not keep_features[j]:
                    continue
                corr, _ = pearsonr(data[:, i], data[:, j])
                if abs(corr) > self.pcc_threshold:
                    keep_features[j] = False
        
        selected_indices = [i for i, keep in enumerate(keep_features) if keep]
        self.selected_feature_indices_ = selected_indices
        
        return data[:, selected_indices]
    
    def get_selected_features(self):
        """Return indices of selected features after pruning."""
        return self.selected_feature_indices_


class GrangerRamanathanAveraging:
    """
    Granger-Ramanathan Averaging (GRA) for model ensemble fusion.
    
    This method combines predictions from multiple base models using
    optimal weighting based on constrained regression.
    """
    
    def __init__(self, constraint_type='constrained'):
        """
        Parameters:
        -----------
        constraint_type : str
            'constrained' (sum of weights = 1) or 'unconstrained'
        """
        self.constraint_type = constraint_type
        self.weights_ = None
    
    def fuse(self, predictions_list, y_true=None):
        """
        Fuse multiple model predictions using GRA.
        
        Parameters:
        -----------
        predictions_list : list of np.ndarray
            List of prediction arrays (each n_samples x 1)
        y_true : np.ndarray, optional
            True target values for weight optimization
        
        Returns:
        --------
        np.ndarray: Fused predictions
        """
        n_models = len(predictions_list)
        n_samples = predictions_list[0].shape[0]
        
        # Stack predictions into matrix
        P = np.column_stack(predictions_list)
        
        if y_true is not None:
            # Optimize weights using constrained least squares
            self.weights_ = self._optimize_weights(P, y_true)
        
        # Compute weighted average
        if self.weights_ is None:
            # Equal weights if not optimized
            self.weights_ = np.ones(n_models) / n_models
        
        fused_predictions = np.dot(P, self.weights_)
        
        return fused_predictions
    
    def _optimize_weights(self, P, y_true):
        """
        Optimize weights using constrained least squares.
        """
        n_models = P.shape[1]
        
        # Solve for weights: minimize ||Pw - y||^2 subject to sum(w) = 1
        # This is a quadratic programming problem
        from scipy.optimize import minimize
        
        def objective(w):
            return np.mean((np.dot(P, w) - y_true) ** 2)
        
        if self.constraint_type == 'constrained':
            constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
            bounds = [(0, 1) for _ in range(n_models)]
        else:
            constraints = None
            bounds = None
        
        result = minimize(objective, 
                         x0=np.ones(n_models) / n_models,
                         method='SLSQP',
                         bounds=bounds,
                         constraints=constraints)
        
        return result.x
    
    def get_weights(self):
        """Return optimized weights for each model."""
        return self.weights_


class MultiBlockFusion:
    """
    Complete multi-block data fusion pipeline.
    """
    
    def __init__(self, fusion_method='sc', standardize=True):
        """
        Parameters:
        -----------
        fusion_method : str
            'sc' (Simple Concatenation), 'opa_pcc', or 'gra'
        standardize : bool
            Whether to standardize data before fusion
        """
        self.fusion_method = fusion_method
        self.standardize = standardize
        
        if fusion_method == 'sc':
            self.fuser = SimpleConcatenation(standardize=standardize)
        elif fusion_method == 'opa_pcc':
            self.fuser = OPAPCCFusion()
        elif fusion_method == 'gra':
            self.fuser = GrangerRamanathanAveraging()
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
    
    def fuse(self, data_blocks, block_names=None, y_true=None):
        """
        Fuse multiple data blocks.
        """
        if self.fusion_method == 'gra':
            # GRA requires model predictions, not raw data
            # This is typically used at the prediction level
            if y_true is None:
                raise ValueError("GRA requires y_true for weight optimization")
            return self.fuser.fuse(data_blocks, y_true)
        else:
            return self.fuser.fuse(data_blocks, block_names)
    
    def get_fuser(self):
        """Return the underlying fuser object."""
        return self.fuser