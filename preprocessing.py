"""
Spectral preprocessing module for soil spectroscopy data.
Implements SNV, MSC, Savitzky-Golay smoothing, and derivative transformations.
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from sklearn.base import BaseEstimator, TransformerMixin


class StandardNormalVariate(BaseEstimator, TransformerMixin):
    """Standard Normal Variate (SNV) transformation for spectral data."""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        mean = np.mean(X, axis=1, keepdims=True)
        std = np.std(X, axis=1, keepdims=True)
        return (X - mean) / std
    
    def fit_transform(self, X, y=None):
        return self.transform(X)


class MultiplicativeScatterCorrection(BaseEstimator, TransformerMixin):
    """Multiplicative Scatter Correction (MSC) for spectral data."""
    
    def __init__(self, reference_spectrum=None):
        self.reference_spectrum = reference_spectrum
    
    def fit(self, X, y=None):
        X = np.asarray(X)
        if self.reference_spectrum is None:
            self.reference_spectrum_ = np.mean(X, axis=0)
        else:
            self.reference_spectrum_ = np.asarray(self.reference_spectrum)
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        X_corrected = np.zeros_like(X)
        
        for i, spectrum in enumerate(X):
            # Linear regression: spectrum ~ reference
            coeffs = np.polyfit(self.reference_spectrum_, spectrum, 1)
            # Apply correction
            X_corrected[i] = (spectrum - coeffs[1]) / coeffs[0]
        
        return X_corrected
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)


class SavitzkyGolaySmoothing(BaseEstimator, TransformerMixin):
    """Savitzky-Golay smoothing filter for spectral data."""
    
    def __init__(self, window_length=11, polyorder=2, deriv=0, delta=1.0):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
        self.delta = delta
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        return signal.savgol_filter(
            X, 
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
            delta=self.delta,
            axis=1
        )
    
    def fit_transform(self, X, y=None):
        return self.transform(X)


class GaussianSmoothing(BaseEstimator, TransformerMixin):
    """Gaussian smoothing for spectral data."""
    
    def __init__(self, sigma=1.0):
        self.sigma = sigma
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        return gaussian_filter1d(X, sigma=self.sigma, axis=1)
    
    def fit_transform(self, X, y=None):
        return self.transform(X)


class SpectralPreprocessingPipeline:
    """
    Complete preprocessing pipeline for soil spectroscopy data.
    """
    
    def __init__(self, apply_snv=True, apply_msc=False, 
                 savgol_window=11, savgol_order=2,
                 first_derivative=False, second_derivative=False):
        self.apply_snv = apply_snv
        self.apply_msc = apply_msc
        self.savgol_window = savgol_window
        self.savgol_order = savgol_order
        self.first_derivative = first_derivative
        self.second_derivative = second_derivative
        
        self.transformers = []
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = np.asarray(X)
        
        # Step 1: Smoothing
        X = signal.savgol_filter(X, self.savgol_window, self.savgol_order, axis=1)
        
        # Step 2: MSC (if applied)
        if self.apply_msc:
            msc = MultiplicativeScatterCorrection()
            X = msc.fit_transform(X)
        
        # Step 3: SNV (if applied)
        if self.apply_snv:
            snv = StandardNormalVariate()
            X = snv.fit_transform(X)
        
        # Step 4: First derivative
        if self.first_derivative:
            X = signal.savgol_filter(X, self.savgol_window, self.savgol_order, 
                                      deriv=1, delta=1.0, axis=1)
        
        # Step 5: Second derivative
        if self.second_derivative:
            X = signal.savgol_filter(X, self.savgol_window, self.savgol_order, 
                                      deriv=2, delta=1.0, axis=1)
        
        return X
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)


def load_spectral_data(filepath, filetype='csv'):
    """
    Load spectral data from CSV or other formats.
    
    Parameters:
    -----------
    filepath : str
        Path to the data file
    filetype : str
        'csv' or 'excel'
    
    Returns:
    --------
    pd.DataFrame: Loaded spectral data
    """
    if filetype == 'csv':
        return pd.read_csv(filepath)
    elif filetype == 'excel':
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported filetype: {filetype}")


def prepare_data_for_ml(spectral_data, target_columns, feature_columns=None):
    """
    Prepare spectral data for machine learning.
    
    Parameters:
    -----------
    spectral_data : pd.DataFrame
        DataFrame containing spectral and target data
    target_columns : list
        List of column names for target variables (HMs, MPs)
    feature_columns : list, optional
        List of column names for features (wavelengths)
    
    Returns:
    --------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target matrix
    feature_names : list
        Names of features
    """
    if feature_columns is None:
        # Assume all numeric columns except targets are features
        feature_columns = [col for col in spectral_data.columns 
                          if col not in target_columns and 
                          np.issubdtype(spectral_data[col].dtype, np.number)]
    
    X = spectral_data[feature_columns].values
    y = spectral_data[target_columns].values
    
    return X, y, feature_columns