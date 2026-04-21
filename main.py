"""
Main execution pipeline for the Biogeochemistry ML Framework.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import (
    StandardNormalVariate, MultiplicativeScatterCorrection,
    SavitzkyGolaySmoothing, SpectralPreprocessingPipeline,
    load_spectral_data, prepare_data_for_ml
)
from src.feature_selection import CARSFeatureSelector, VIPSelector, BorutaFeatureSelector
from src.data_fusion import MultiBlockFusion, SimpleConcatenation, OPAPCCFusion
from src.models import PLSRModel, RandomForestModel, XGBoostModel, BPNNModel, ModelEnsemble
from src.evaluation import (
    calculate_metrics, cross_validate_model, plot_predictions, plot_residuals,
    plot_feature_importance, SHAPAnalyzer, compare_models, plot_model_comparison
)
from src.remediation import (
    LangmuirIsotherm, FreundlichIsotherm, BiocharRemediationOptimizer,
    calculate_immobilization_efficiency, predict_biochar_dosage
)


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_sample_data(n_samples=200, n_features=100, seed=42):
    """
    Generate synthetic sample data for testing.
    In production, replace with actual spectral data loading.
    """
    np.random.seed(seed)
    
    # Simulate spectral features (wavelengths)
    wavelengths = np.linspace(400, 2500, n_features)
    X = np.random.randn(n_samples, n_features) * 0.5
    
    # Add some structure to simulate real spectra
    for i in range(n_samples):
        # Simulate absorption features
        X[i] += 0.5 * np.exp(-((wavelengths - 500) / 100) ** 2)
        X[i] += 0.3 * np.exp(-((wavelengths - 1400) / 200) ** 2)
        X[i] += 0.4 * np.exp(-((wavelengths - 1900) / 150) ** 2)
        X[i] += np.random.randn(n_features) * 0.1
    
    # Simulate target variables (HMs and MPs)
    y_Cd = 2.0 + 0.5 * X[:, 20] + 0.3 * X[:, 45] + np.random.randn(n_samples) * 0.5
    y_Pb = 50.0 + 10.0 * X[:, 10] + 8.0 * X[:, 60] + np.random.randn(n_samples) * 5.0
    y_As = 10.0 + 2.0 * X[:, 30] + 1.5 * X[:, 75] + np.random.randn(n_samples) * 1.0
    y_MP = 1000.0 + 500.0 * X[:, 5] + 300.0 * X[:, 80] + np.random.randn(n_samples) * 200.0
    
    y = np.column_stack([y_Cd, y_Pb, y_As, y_MP])
    
    # Create DataFrame
    columns = [f'Wavelength_{int(w)}' for w in wavelengths]
    df = pd.DataFrame(X, columns=columns)
    df['Cd_mg_kg'] = y_Cd
    df['Pb_mg_kg'] = y_Pb
    df['As_mg_kg'] = y_As
    df['MP_particles_kg'] = y_MP
    
    return df, wavelengths


def preprocess_spectra(X, config):
    """
    Apply spectral preprocessing pipeline.
    """
    preproc_config = config['preprocessing']
    
    pipeline = SpectralPreprocessingPipeline(
        apply_snv=preproc_config['snv'],
        apply_msc=preproc_config['msc'],
        savgol_window=preproc_config['savgol_window'],
        savgol_order=preproc_config['savgol_order'],
        first_derivative=(preproc_config['derivative_order'] == 1),
        second_derivative=(preproc_config['derivative_order'] == 2)
    )
    
    X_preprocessed = pipeline.fit_transform(X)
    return X_preprocessed, pipeline


def select_features(X, y, config):
    """
    Apply feature selection using CARS, VIP, or Boruta.
    """
    fs_config = config['feature_selection']
    method = fs_config['method']
    
    if method == 'cars':
        selector = CARSFeatureSelector(
            n_iter=fs_config['cars_n_iter'],
            cv_folds=fs_config['cars_fold']
        )
    elif method == 'vip':
        selector = VIPSelector()
    elif method == 'boruta':
        selector = BorutaFeatureSelector()
    else:
        return X, None
    
    X_selected = selector.fit_transform(X, y)
    return X_selected, selector


def fuse_data_blocks(data_blocks, config):
    """
    Fuse multiple spectral data blocks.
    """
    fusion_config = config['data_fusion']
    methods = fusion_config['methods']
    
    fused_data = {}
    
    for method in methods:
        fuser = MultiBlockFusion(fusion_method=method)
        fused = fuser.fuse(data_blocks)
        fused_data[method] = fused
    
    return fused_data


def train_models(X_train, y_train, config):
    """
    Train all models with hyperparameter tuning.
    """
    models_config = config['models']
    
    # Initialize models
    plsr = PLSRModel(max_components=20, cv_folds=5)
    rf = RandomForestModel(tune_hyperparameters=True, cv_folds=5, n_iter=20)
    xgb = XGBoostModel(tune_hyperparameters=True, cv_folds=5, n_iter=20)
    
    # Train each model
    print("Training PLSR model...")
    plsr.fit(X_train, y_train)
    
    print("Training Random Forest model...")
    rf.fit(X_train, y_train)
    
    print("Training XGBoost model...")
    xgb.fit(X_train, y_train)
    
    # Create ensemble
    ensemble_models = {
        'PLSR': plsr,
        'Random Forest': rf,
        'XGBoost': xgb
    }
    
    ensemble = ModelEnsemble(ensemble_models, fusion_method='weighted')
    ensemble.fit(X_train, y_train)
    
    models = {
        'plsr': plsr,
        'random_forest': rf,
        'xgboost': xgb,
        'ensemble': ensemble
    }
    
    return models


def evaluate_models(models, X_test, y_test, feature_names):
    """
    Evaluate all models and generate plots.
    """
    results = {}
    target_names = ['Cd', 'Pb', 'As', 'MP']
    
    # For multi-output evaluation, evaluate each target separately
    for i, target in enumerate(target_names):
        y_test_target = y_test[:, i]
        
        for name, model in models.items():
            y_pred = model.predict(X_test)
            
            # For ensemble, predictions are already 1D
            if len(y_pred.shape) > 1:
                y_pred_target = y_pred[:, i]
            else:
                y_pred_target = y_pred
            
            metrics = calculate_metrics(y_test_target, y_pred_target)
            
            if name not in results:
                results[name] = {}
            results[name][target] = metrics
            
            print(f"\n{name} - {target}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
    
    return results


def plot_results(models, X_test, y_test, feature_names, target_names=['Cd', 'Pb', 'As', 'MP']):
    """
    Generate comprehensive result plots.
    """
    # Create results directory
    os.makedirs('data/results/plots', exist_ok=True)
    
    for i, target in enumerate(target_names):
        y_test_target = y_test[:, i]
        
        for name, model in models.items():
            y_pred = model.predict(X_test)
            if len(y_pred.shape) > 1:
                y_pred_target = y_pred[:, i]
            else:
                y_pred_target = y_pred
            
            # Prediction plot
            fig1 = plot_predictions(y_test_target, y_pred_target, 
                                    f"{name} - {target} Prediction")
            fig1.savefig(f'data/results/plots/{name}_{target}_prediction.png', dpi=150)
            plt.close(fig1)
            
            # Residuals plot
            fig2 = plot_residuals(y_test_target, y_pred_target)
            fig2.savefig(f'data/results/plots/{name}_{target}_residuals.png', dpi=150)
            plt.close(fig2)
            
            # Feature importance (for tree-based models)
            if hasattr(model, 'get_feature_importances'):
                importances = model.get_feature_importances()
                if importances is not None:
                    fig3 = plot_feature_importance(feature_names, importances, top_n=20,
                                                   title=f"{name} - {target} Feature Importance")
                    fig3.savefig(f'data/results/plots/{name}_{target}_importance.png', dpi=150)
                    plt.close(fig3)


def shap_analysis(model, X_train, X_test, feature_names, target_idx=0):
    """
    Perform SHAP analysis for model interpretation.
    """
    # Get model predictions for specific target
    def predict_fn(x):
        pred = model.predict(x)
        if len(pred.shape) > 1:
            return pred[:, target_idx]
        return pred
    
    # Create a wrapper model for SHAP
    class ModelWrapper:
        def __init__(self, predict_fn):
            self.predict = predict_fn
    
    wrapped_model = ModelWrapper(predict_fn)
    
    # Initialize SHAP analyzer
    analyzer = SHAPAnalyzer(wrapped_model, feature_names=feature_names)
    analyzer.fit(X_train)
    
    # Explain test set
    shap_values = analyzer.explain(X_test)
    
    # Generate plots
    fig1 = analyzer.plot_importance(max_display=20)
    fig1.savefig('data/results/plots/shap_importance.png', dpi=150)
    plt.close(fig1)
    
    fig2 = analyzer.plot_summary(X_test, max_display=20)
    fig2.savefig('data/results/plots/shap_summary.png', dpi=150)
    plt.close(fig2)
    
    # Get feature importance DataFrame
    importance_df = analyzer.get_feature_importance_df()
    importance_df.to_csv('data/results/shap_feature_importance.csv', index=False)
    
    return analyzer, importance_df


def remediation_analysis():
    """
    Perform remediation analysis with biochar isotherms.
    """
    # Sample data for demonstration
    # In production, use actual experimental data
    Ce_data = {
        'rice_husk': np.array([1, 5, 10, 20, 50, 100]),
        'sewage_sludge': np.array([1, 5, 10, 20, 50, 100]),
        'wood_chips': np.array([1, 5, 10, 20, 50, 100])
    }
    
    qe_data = {
        'rice_husk': np.array([8.2, 25.6, 42.3, 58.7, 72.4, 78.9]),
        'sewage_sludge': np.array([5.4, 18.2, 32.1, 45.6, 56.2, 62.3]),
        'wood_chips': np.array([6.8, 21.4, 38.5, 52.3, 65.8, 71.2])
    }
    
    biochar_types = ['rice_husk', 'sewage_sludge', 'wood_chips']
    
    # Fit isotherms
    optimizer = BiocharRemediationOptimizer()
    optimizer.fit_isotherms(Ce_data, qe_data, biochar_types)
    
    # Select optimal biochar
    optimal = optimizer.select_optimal_biochar(target_concentration=20, metal_type='Cd')
    print("\nOptimal Biochar Selection:")
    print(f"  Biochar: {optimal['biochar']}")
    print(f"  Predicted uptake: {optimal['predicted_uptake_mg_g']:.2f} mg/g")
    print(f"  Qmax (Langmuir): {optimal['Qmax_mg_g']:.2f} mg/g")
    print(f"  Kf (Freundlich): {optimal['Kf']:.2f}")
    
    # Plot isotherm comparison
    fig = optimizer.plot_isotherm_comparison(Ce_data, qe_data, biochar_types, 'Cadmium')
    fig.savefig('data/results/plots/isotherm_comparison.png', dpi=150)
    plt.close(fig)
    
    # Calculate required dosage
    dosage = predict_biochar_dosage(target_removal=0.8, q_pred=optimal['predicted_uptake_mg_g'],
                                    C_initial=20, soil_mass=1.0)
    print(f"  Required biochar dosage for 80% removal: {dosage:.2f} g per kg soil")
    
    return optimizer, optimal


def save_models(models, preprocessor, selector, filepath='data/results/models/'):
    """
    Save trained models to disk.
    """
    os.makedirs(filepath, exist_ok=True)
    
    for name, model in models.items():
        joblib.dump(model, f'{filepath}/{name}_model.pkl')
        print(f"Saved {name} model to {filepath}/{name}_model.pkl")
    
    if preprocessor:
        joblib.dump(preprocessor, f'{filepath}/preprocessor.pkl')
    
    if selector:
        joblib.dump(selector, f'{filepath}/feature_selector.pkl')


def load_models(filepath='data/results/models/'):
    """
    Load saved models from disk.
    """
    models = {}
    
    model_files = ['plsr_model.pkl', 'random_forest_model.pkl', 'xgboost_model.pkl', 'ensemble_model.pkl']
    for model_file in model_files:
        if os.path.exists(f'{filepath}/{model_file}'):
            name = model_file.replace('_model.pkl', '')
            models[name] = joblib.load(f'{filepath}/{model_file}')
    
    preprocessor = joblib.load(f'{filepath}/preprocessor.pkl') if os.path.exists(f'{filepath}/preprocessor.pkl') else None
    selector = joblib.load(f'{filepath}/feature_selector.pkl') if os.path.exists(f'{filepath}/feature_selector.pkl') else None
    
    return models, preprocessor, selector


def main():
    """
    Main execution function.
    """
    print("=" * 60)
    print("Biogeochemistry ML Framework - Soil Contamination Prediction")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    print("\n✓ Configuration loaded")
    
    # Generate or load data
    print("\n📊 Loading data...")
    df, wavelengths = generate_sample_data(n_samples=300, n_features=100)
    print(f"  Data shape: {df.shape}")
    print(f"  Features: {df.shape[1] - 4} spectral features, 4 target variables")
    
    # Prepare features and targets
    target_cols = ['Cd_mg_kg', 'Pb_mg_kg', 'As_mg_kg', 'MP_particles_kg']
    feature_cols = [col for col in df.columns if col not in target_cols]
    
    X, y, feature_names = prepare_data_for_ml(df, target_cols, feature_cols)
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target matrix shape: {y.shape}")
    
    # Train-test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    print(f"\n  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Preprocess spectra
    print("\n🔧 Preprocessing spectra...")
    X_train_preproc, preprocessor = preprocess_spectra(X_train, config)
    X_test_preproc = preprocessor.transform(X_test)
    print(f"  Preprocessed training shape: {X_train_preproc.shape}")
    
    # Feature selection
    print("\n🔍 Performing feature selection...")
    X_train_selected, selector = select_features(X_train_preproc, y_train[:, 0], config)
    
    if selector is not None:
        X_test_selected = selector.transform(X_test_preproc)
        print(f"  Selected features: {X_train_selected.shape[1]} from {X_train_preproc.shape[1]}")
    else:
        X_train_selected = X_train_preproc
        X_test_selected = X_test_preproc
        print("  No feature selection applied")
    
    # Train models
    print("\n🤖 Training models...")
    models = train_models(X_train_selected, y_train, config)
    
    # Evaluate models
    print("\n📈 Evaluating models...")
    evaluation_results = evaluate_models(models, X_test_selected, y_test, feature_names)
    
    # Generate plots
    print("\n📊 Generating plots...")
    plot_results(models, X_test_selected, y_test, feature_names)
    
    # SHAP analysis for best model
    print("\n🔮 Performing SHAP analysis...")
    best_model_name = max(evaluation_results.keys(), 
                          key=lambda x: np.mean([evaluation_results[x][target]['R²'] 
                                                for target in evaluation_results[x]]))
    print(f"  Best model: {best_model_name}")
    
    best_model = models[best_model_name]
    shap_analyzer, importance_df = shap_analysis(best_model, X_train_selected, X_test_selected,
                                                  feature_names, target_idx=0)
    print(f"  Top 5 features by SHAP importance:")
    for i, row in importance_df.head(5).iterrows():
        print(f"    {row['Feature']}: {row['Mean |SHAP|']:.4f}")
    
    # Remediation analysis
    print("\n🌱 Performing remediation analysis...")
    remediation_optimizer, optimal_biochar = remediation_analysis()
    
    # Save models
    print("\n💾 Saving models...")
    save_models(models, preprocessor, selector)
    
    print("\n" + "=" * 60)
    print("✅ Pipeline completed successfully!")
    print("=" * 60)
    print("\nResults saved to: data/results/")
    print("  - Plots: data/results/plots/")
    print("  - Models: data/results/models/")
    print("  - SHAP importance: data/results/shap_feature_importance.csv")
    print("\nTo launch the dashboard: streamlit run src/gui.py")
    
    return models, preprocessor, selector, evaluation_results


if __name__ == "__main__":
    main()