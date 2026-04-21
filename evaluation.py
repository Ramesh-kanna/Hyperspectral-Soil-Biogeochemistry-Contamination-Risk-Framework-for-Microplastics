"""
Model evaluation module with metrics, cross-validation, and SHAP analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import shap
import warnings
warnings.filterwarnings('ignore')


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression evaluation metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted target values
    
    Returns:
    --------
    dict: Dictionary of metrics (R², RMSE, RPD, MAE, MAPE)
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    
    # R-squared
    r2 = r2_score(y_true, y_pred)
    
    # Root Mean Square Error
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Ratio of Performance to Deviation (RPD)
    std_dev = np.std(y_true)
    rpd = std_dev / rmse if rmse > 0 else np.inf
    
    # Mean Absolute Error
    mae = mean_absolute_error(y_true, y_pred)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    return {
        'R²': r2,
        'RMSE': rmse,
        'RPD': rpd,
        'MAE': mae,
        'MAPE (%)': mape
    }


def cross_validate_model(model, X, y, cv_folds=5, metrics=['r2', 'rmse', 'rpd']):
    """
    Perform cross-validation and return detailed results.
    
    Parameters:
    -----------
    model : sklearn-like model
        Fitted or unfitted model
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    cv_folds : int
        Number of cross-validation folds
    metrics : list
        List of metrics to compute
    
    Returns:
    --------
    dict: Cross-validation results
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Cross-validated predictions
    y_pred = cross_val_predict(model, X, y, cv=kf)
    
    # Calculate metrics
    metrics_results = calculate_metrics(y, y_pred)
    
    # Per-fold scores
    fold_scores = {}
    for metric in metrics:
        if metric == 'r2':
            scoring = 'r2'
        elif metric == 'rmse':
            scoring = 'neg_root_mean_squared_error'
        else:
            scoring = 'r2'
        
        scores = cross_val_score(model, X, y, cv=kf, scoring=scoring)
        if scoring == 'neg_root_mean_squared_error':
            scores = -scores
        fold_scores[metric] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'scores': scores.tolist()
        }
    
    return {
        'metrics': metrics_results,
        'fold_scores': fold_scores,
        'predictions': y_pred.tolist(),
        'true_values': y.tolist()
    }


def plot_predictions(y_true, y_pred, title="Prediction vs True Values"):
    """
    Plot predicted vs true values.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', s=60)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    
    # Trend line
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    ax.plot(y_true, p(y_true), 'b-', lw=2, alpha=0.5, label=f'Trend line (slope={z[0]:.3f})')
    
    # Labels and title
    ax.set_xlabel('True Values', fontsize=12)
    ax.set_ylabel('Predicted Values', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add R² annotation
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes, 
            fontsize=12, verticalalignment='top')
    
    plt.tight_layout()
    return fig


def plot_residuals(y_true, y_pred):
    """
    Plot residuals analysis.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Residuals vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', s=60)
    axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0].set_xlabel('Predicted Values', fontsize=12)
    axes[0].set_ylabel('Residuals', fontsize=12)
    axes[0].set_title('Residuals vs Predicted', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Histogram of residuals
    axes[1].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Residuals', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Distribution of Residuals', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_feature_importance(feature_names, importances, top_n=20, title="Feature Importance"):
    """
    Plot feature importance bar chart.
    """
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    
    bars = ax.barh(range(len(sorted_names)), sorted_importances, color='steelblue')
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, sorted_importances)):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.4f}', va='center', fontsize=9)
    
    plt.tight_layout()
    return fig


class SHAPAnalyzer:
    """
    SHAP (SHapley Additive exPlanations) analyzer for model interpretation.
    """
    
    def __init__(self, model, feature_names=None, background_size=100):
        """
        Parameters:
        -----------
        model : sklearn-like model
            Trained model with predict method
        feature_names : list
            Names of features
        background_size : int
            Number of background samples for KernelExplainer
        """
        self.model = model
        self.feature_names = feature_names
        self.background_size = background_size
        self.explainer = None
        self.shap_values = None
    
    def fit(self, X_background):
        """
        Initialize SHAP explainer.
        """
        X_background = np.asarray(X_background)
        
        # Choose explainer based on model type
        try:
            # Try TreeExplainer for tree-based models
            self.explainer = shap.TreeExplainer(self.model)
        except:
            # Fallback to KernelExplainer
            def predict_fn(x):
                return self.model.predict(x)
            
            # Sample background data
            if X_background.shape[0] > self.background_size:
                indices = np.random.choice(X_background.shape[0], self.background_size, replace=False)
                X_background_sample = X_background[indices]
            else:
                X_background_sample = X_background
            
            self.explainer = shap.KernelExplainer(predict_fn, X_background_sample)
        
        return self
    
    def explain(self, X):
        """
        Calculate SHAP values for predictions.
        """
        X = np.asarray(X)
        self.shap_values = self.explainer.shap_values(X)
        return self.shap_values
    
    def plot_summary(self, X=None, max_display=20):
        """
        Create SHAP summary plot.
        """
        if self.shap_values is None:
            if X is not None:
                self.explain(X)
            else:
                raise ValueError("No SHAP values computed. Call explain() first.")
        
        if self.feature_names is not None:
            shap.summary_plot(self.shap_values, X, feature_names=self.feature_names,
                            max_display=max_display, show=False)
        else:
            shap.summary_plot(self.shap_values, X, max_display=max_display, show=False)
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_importance(self, max_display=20):
        """
        Create SHAP feature importance bar plot.
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values computed. Call explain() first.")
        
        shap.summary_plot(self.shap_values, feature_names=self.feature_names,
                         plot_type="bar", max_display=max_display, show=False)
        plt.tight_layout()
        return plt.gcf()
    
    def plot_dependence(self, feature_idx, X, feature_name=None):
        """
        Create SHAP dependence plot for a specific feature.
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values computed. Call explain() first.")
        
        feature = feature_name if feature_name else self.feature_names[feature_idx]
        shap.dependence_plot(feature_idx, self.shap_values, X,
                            feature_names=self.feature_names, show=False)
        plt.tight_layout()
        return plt.gcf()
    
    def get_feature_importance_df(self):
        """
        Return DataFrame with SHAP-based feature importance.
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values computed. Call explain() first.")
        
        if self.feature_names is None:
            self.feature_names = [f"Feature_{i}" for i in range(self.shap_values.shape[1])]
        
        mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean |SHAP|': mean_abs_shap
        }).sort_values('Mean |SHAP|', ascending=False)
        
        return importance_df


def compare_models(models_dict, X, y, cv_folds=5):
    """
    Compare multiple models using cross-validation.
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary of model name to model instance
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    cv_folds : int
        Number of cross-validation folds
    
    Returns:
    --------
    pd.DataFrame: Comparison results
    """
    results = []
    
    for name, model in models_dict.items():
        print(f"Evaluating {name}...")
        cv_results = cross_validate_model(model, X, y, cv_folds)
        
        results.append({
            'Model': name,
            'R²': cv_results['metrics']['R²'],
            'RMSE': cv_results['metrics']['RMSE'],
            'RPD': cv_results['metrics']['RPD'],
            'MAE': cv_results['metrics']['MAE'],
            'MAPE (%)': cv_results['metrics']['MAPE (%)']
        })
    
    results_df = pd.DataFrame(results)
    return results_df.sort_values('R²', ascending=False)


def plot_model_comparison(results_df, metric='R²'):
    """
    Plot model comparison bar chart.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(results_df['Model'], results_df[metric], color='steelblue')
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f'Model Comparison - {metric}', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, results_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig