"""
Remediation modeling module for biochar sorption isotherms.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score


class LangmuirIsotherm:
    """
    Langmuir adsorption isotherm.
    
    Equation: qe = (Qmax * b * Ce) / (1 + b * Ce)
    where:
        qe = equilibrium adsorption capacity (mg/g)
        Ce = equilibrium concentration (mg/L)
        Qmax = maximum adsorption capacity (mg/g)
        b = Langmuir constant related to affinity (L/mg)
    """
    
    def __init__(self):
        self.Qmax = None
        self.b = None
        self.r2 = None
    
    def langmuir_eq(self, Ce, Qmax, b):
        """Langmuir equation."""
        return (Qmax * b * Ce) / (1 + b * Ce)
    
    def linear_form(self, Ce, qe):
        """Linear form: Ce/qe = 1/(Qmax*b) + Ce/Qmax"""
        return Ce / qe
    
    def fit(self, Ce, qe):
        """
        Fit Langmuir model to data.
        
        Parameters:
        -----------
        Ce : array-like
            Equilibrium concentrations (mg/L)
        qe : array-like
            Equilibrium adsorption capacities (mg/g)
        """
        Ce = np.asarray(Ce).ravel()
        qe = np.asarray(qe).ravel()
        
        # Use non-linear fitting
        try:
            popt, _ = curve_fit(self.langmuir_eq, Ce, qe, maxfev=5000)
            self.Qmax, self.b = popt
        except:
            # Fallback to linear regression on linearized form
            Ce_qe = Ce / qe
            coeffs = np.polyfit(Ce, Ce_qe, 1)
            self.Qmax = 1 / coeffs[0]
            self.b = 1 / (coeffs[1] * self.Qmax)
        
        # Calculate R²
        qe_pred = self.predict(Ce)
        self.r2 = r2_score(qe, qe_pred)
        
        return self
    
    def predict(self, Ce):
        """Predict adsorption capacity at given concentrations."""
        Ce = np.asarray(Ce).ravel()
        return self.langmuir_eq(Ce, self.Qmax, self.b)
    
    def get_params(self):
        """Return model parameters."""
        return {'Qmax': self.Qmax, 'b': self.b, 'r2': self.r2}
    
    def calculate_rl(self, C0):
        """
        Calculate dimensionless separation factor RL = 1 / (1 + b * C0)
        RL indicates favorable adsorption:
        RL > 1: unfavorable
        RL = 1: linear
        0 < RL < 1: favorable
        RL = 0: irreversible
        """
        return 1 / (1 + self.b * np.asarray(C0))
    
    def plot(self, Ce, qe, title="Langmuir Isotherm"):
        """Plot Langmuir isotherm fit."""
        Ce_sorted = np.sort(Ce)
        qe_pred = self.predict(Ce_sorted)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Experimental data
        ax.scatter(Ce, qe, color='blue', alpha=0.7, label='Experimental data')
        
        # Fitted model
        ax.plot(Ce_sorted, qe_pred, 'r-', lw=2, 
                label=f'Langmuir fit (Qmax={self.Qmax:.2f}, b={self.b:.4f})')
        
        ax.set_xlabel('Equilibrium Concentration, Ce (mg/L)', fontsize=12)
        ax.set_ylabel('Adsorption Capacity, qe (mg/g)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add R² annotation
        ax.text(0.05, 0.95, f'R² = {self.r2:.4f}', transform=ax.transAxes,
                fontsize=12, verticalalignment='top')
        
        plt.tight_layout()
        return fig


class FreundlichIsotherm:
    """
    Freundlich adsorption isotherm.
    
    Equation: qe = Kf * Ce^(1/n)
    where:
        qe = equilibrium adsorption capacity (mg/g)
        Ce = equilibrium concentration (mg/L)
        Kf = Freundlich constant (mg/g) * (L/mg)^(1/n)
        n = heterogeneity factor
    """
    
    def __init__(self):
        self.Kf = None
        self.n = None
        self.r2 = None
    
    def freundlich_eq(self, Ce, Kf, n):
        """Freundlich equation."""
        return Kf * (Ce ** (1/n))
    
    def linear_form(self, Ce, qe):
        """Linear form: log(qe) = log(Kf) + (1/n) * log(Ce)"""
        return np.log(qe), np.log(Ce)
    
    def fit(self, Ce, qe):
        """
        Fit Freundlich model to data.
        """
        Ce = np.asarray(Ce).ravel()
        qe = np.asarray(qe).ravel()
        
        # Non-linear fitting
        try:
            popt, _ = curve_fit(self.freundlich_eq, Ce, qe, maxfev=5000)
            self.Kf, self.n = popt
        except:
            # Fallback to linear regression on log-log form
            log_qe = np.log(qe)
            log_Ce = np.log(Ce)
            coeffs = np.polyfit(log_Ce, log_qe, 1)
            self.n = 1 / coeffs[0]
            self.Kf = np.exp(coeffs[1])
        
        # Calculate R²
        qe_pred = self.predict(Ce)
        self.r2 = r2_score(qe, qe_pred)
        
        return self
    
    def predict(self, Ce):
        """Predict adsorption capacity at given concentrations."""
        Ce = np.asarray(Ce).ravel()
        return self.freundlich_eq(Ce, self.Kf, self.n)
    
    def get_params(self):
        """Return model parameters."""
        return {'Kf': self.Kf, 'n': self.n, 'r2': self.r2}
    
    def plot(self, Ce, qe, title="Freundlich Isotherm"):
        """Plot Freundlich isotherm fit."""
        Ce_sorted = np.sort(Ce)
        qe_pred = self.predict(Ce_sorted)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Experimental data
        ax.scatter(Ce, qe, color='green', alpha=0.7, label='Experimental data')
        
        # Fitted model
        ax.plot(Ce_sorted, qe_pred, 'r-', lw=2,
                label=f'Freundlich fit (Kf={self.Kf:.2f}, n={self.n:.3f})')
        
        ax.set_xlabel('Equilibrium Concentration, Ce (mg/L)', fontsize=12)
        ax.set_ylabel('Adsorption Capacity, qe (mg/g)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add R² annotation
        ax.text(0.05, 0.95, f'R² = {self.r2:.4f}', transform=ax.transAxes,
                fontsize=12, verticalalignment='top')
        
        plt.tight_layout()
        return fig


class BiocharRemediationOptimizer:
    """
    Biochar-based remediation optimization using ML predictions.
    """
    
    def __init__(self):
        self.isotherm_models = {}
        self.optimal_biochar_ = None
        self.recommendation_model_ = None
    
    def fit_isotherms(self, Ce_data, qe_data, biochar_types):
        """
        Fit isotherm models for multiple biochar types.
        
        Parameters:
        -----------
        Ce_data : dict
            Dictionary of biochar type to equilibrium concentration array
        qe_data : dict
            Dictionary of biochar type to adsorption capacity array
        biochar_types : list
            List of biochar types
        """
        for biochar in biochar_types:
            Ce = np.asarray(Ce_data[biochar])
            qe = np.asarray(qe_data[biochar])
            
            # Fit both models
            langmuir = LangmuirIsotherm()
            freundlich = FreundlichIsotherm()
            
            langmuir.fit(Ce, qe)
            freundlich.fit(Ce, qe)
            
            self.isotherm_models[biochar] = {
                'langmuir': langmuir,
                'freundlich': freundlich
            }
        
        return self
    
    def select_optimal_biochar(self, target_concentration, metal_type='Cd'):
        """
        Select optimal biochar based on predicted performance.
        """
        results = []
        
        for biochar, models in self.isotherm_models.items():
            langmuir = models['langmuir']
            freundlich = models['freundlich']
            
            # Predict at target concentration
            q_langmuir = langmuir.predict([target_concentration])[0]
            q_freundlich = freundlich.predict([target_concentration])[0]
            
            # Calculate average prediction
            q_avg = (q_langmuir + q_freundlich) / 2
            
            # Calculate RL factor (Langmuir favorability)
            rl = langmuir.calculate_rl(target_concentration)[0]
            
            results.append({
                'biochar': biochar,
                'predicted_uptake_mg_g': q_avg,
                'langmuir_R²': langmuir.r2,
                'freundlich_R²': freundlich.r2,
                'RL_factor': rl,
                'Qmax_mg_g': langmuir.Qmax,
                'Kf': freundlich.Kf,
                'n': freundlich.n
            })
        
        results_df = pd.DataFrame(results)
        # Sort by predicted uptake (highest first)
        self.optimal_biochar_ = results_df.sort_values('predicted_uptake_mg_g', ascending=False).iloc[0]
        
        return self.optimal_biochar_
    
    def train_recommendation_model(self, X_biochar_properties, y_immobilization_efficiency):
        """
        Train ML model to predict immobilization efficiency from biochar properties.
        """
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        
        X = np.asarray(X_biochar_properties)
        y = np.asarray(y_immobilization_efficiency).ravel()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest
        self.recommendation_model_ = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.recommendation_model_.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.recommendation_model_.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"Recommendation Model - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return self.recommendation_model_
    
    def recommend_biochar(self, biochar_properties):
        """
        Recommend optimal biochar based on properties.
        """
        if self.recommendation_model_ is None:
            raise ValueError("Recommendation model not trained. Call train_recommendation_model() first.")
        
        properties = np.asarray(biochar_properties).reshape(1, -1)
        predicted_efficiency = self.recommendation_model_.predict(properties)[0]
        
        return {
            'predicted_immobilization_efficiency': predicted_efficiency,
            'efficiency_rating': self._get_efficiency_rating(predicted_efficiency)
        }
    
    def _get_efficiency_rating(self, efficiency):
        """Categorize efficiency rating."""
        if efficiency >= 80:
            return "Excellent (>80%)"
        elif efficiency >= 60:
            return "Good (60-80%)"
        elif efficiency >= 40:
            return "Moderate (40-60%)"
        else:
            return "Poor (<40%)"
    
    def plot_isotherm_comparison(self, Ce_data, qe_data, biochar_types, target_metal):
        """
        Plot isotherm comparison for multiple biochar types.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(biochar_types)))
        
        for i, biochar in enumerate(biochar_types):
            Ce = np.asarray(Ce_data[biochar])
            qe = np.asarray(qe_data[biochar])
            models = self.isotherm_models[biochar]
            
            # Plot experimental data
            ax.scatter(Ce, qe, color=colors[i], alpha=0.6, s=60, 
                      label=f'{biochar} (exp)')
            
            # Plot fitted Langmuir model
            Ce_sorted = np.sort(Ce)
            qe_pred = models['langmuir'].predict(Ce_sorted)
            ax.plot(Ce_sorted, qe_pred, '--', color=colors[i], alpha=0.7,
                   label=f'{biochar} (Langmuir)')
        
        ax.set_xlabel(f'Equilibrium Concentration, Ce (mg/L)', fontsize=12)
        ax.set_ylabel('Adsorption Capacity, qe (mg/g)', fontsize=12)
        ax.set_title(f'Isotherm Comparison for {target_metal} Removal', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


def calculate_immobilization_efficiency(C_initial, C_final):
    """
    Calculate contaminant immobilization efficiency.
    
    Parameters:
    -----------
    C_initial : float or array
        Initial concentration (mg/L)
    C_final : float or array
        Final concentration after treatment (mg/L)
    
    Returns:
    --------
    float: Immobilization efficiency (%)
    """
    C_initial = np.asarray(C_initial)
    C_final = np.asarray(C_final)
    return ((C_initial - C_final) / C_initial) * 100


def predict_biochar_dosage(target_removal, q_pred, C_initial, soil_mass=1.0):
    """
    Predict required biochar dosage for target removal.
    
    Parameters:
    -----------
    target_removal : float
        Target removal efficiency (0-1)
    q_pred : float
        Predicted adsorption capacity (mg/g)
    C_initial : float
        Initial concentration (mg/L)
    soil_mass : float
        Mass of soil to treat (kg)
    
    Returns:
    --------
    float: Required biochar dosage (g)
    """
    contaminant_mass = C_initial * soil_mass  # mg (assuming 1 L per kg soil)
    removal_mass = contaminant_mass * target_removal
    biochar_mass_g = removal_mass / q_pred
    return biochar_mass_g