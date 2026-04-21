"""
Streamlit-based decision support dashboard for soil contamination assessment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import io
import base64


class SoilContaminationDashboard:
    """
    Interactive dashboard for soil contamination risk assessment and remediation.
    """
    
    def __init__(self):
        self.models = None
        self.preprocessor = None
        self.remediation_optimizer = None
    
    def set_models(self, models, preprocessor=None, remediation_optimizer=None):
        """
        Set trained models for the dashboard.
        """
        self.models = models
        self.preprocessor = preprocessor
        self.remediation_optimizer = remediation_optimizer
    
    def run(self):
        """Run the Streamlit dashboard."""
        st.set_page_config(
            page_title="Soil Contamination Risk Assessment",
            page_icon="🌱",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Custom CSS
        st.markdown("""
        <style>
        .main-title {
            font-size: 2.5rem;
            color: #2E7D32;
            text-align: center;
            margin-bottom: 1rem;
        }
        .subtitle {
            font-size: 1.2rem;
            color: #555;
            text-align: center;
            margin-bottom: 2rem;
        }
        .risk-high {
            background-color: #FFCDD2;
            padding: 0.5rem;
            border-radius: 5px;
            color: #C62828;
            font-weight: bold;
        }
        .risk-medium {
            background-color: #FFE0B2;
            padding: 0.5rem;
            border-radius: 5px;
            color: #EF6C00;
            font-weight: bold;
        }
        .risk-low {
            background-color: #C8E6C9;
            padding: 0.5rem;
            border-radius: 5px;
            color: #2E7D32;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Title
        st.markdown('<div class="main-title">🌍 Soil Contamination Risk Assessment & Remediation Advisor</div>', 
                   unsafe_allow_html=True)
        st.markdown('<div class="subtitle">Powered by Machine Learning | Biogeochemistry of Nutrients and Contaminants</div>', 
                   unsafe_allow_html=True)
        
        # Sidebar
        with st.sidebar:
            st.image("https://via.placeholder.com/300x150?text=Soil+Health", 
                    use_container_width=True)
            st.markdown("### 📊 Input Parameters")
            
            input_method = st.radio(
                "Input Method",
                ["Manual Entry", "Upload Spectral Data", "Use Sample Data"]
            )
            
            st.markdown("---")
            st.markdown("### 📋 About")
            st.info(
                "This tool uses advanced machine learning models (PLSR, Random Forest, XGBoost) "
                "trained on soil spectroscopy data to predict heavy metal and microplastic "
                "concentrations, assess environmental risk, and recommend optimal remediation strategies."
            )
        
        # Main content based on input method
        if input_method == "Manual Entry":
            self._manual_entry_interface()
        elif input_method == "Upload Spectral Data":
            self._upload_interface()
        else:
            self._sample_data_interface()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: #888; font-size: 0.8rem;'>"
            "© 2026 Biogeochemistry ML Project | Soil & Environmental Health Journal Special Issue"
            "</div>",
            unsafe_allow_html=True
        )
    
    def _manual_entry_interface(self):
        """Manual data entry interface."""
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔬 Soil Properties")
            soil_ph = st.slider("Soil pH", 3.0, 9.0, 6.5, 0.1)
            som = st.slider("Soil Organic Matter (%)", 0.5, 10.0, 2.5, 0.1)
            clay = st.slider("Clay Content (%)", 5.0, 60.0, 25.0, 1.0)
            cec = st.slider("CEC (cmol/kg)", 5.0, 40.0, 15.0, 1.0)
        
        with col2:
            st.markdown("#### 🌿 Contamination Indicators")
            suspected_hm = st.multiselect(
                "Suspected Heavy Metals",
                ["Cadmium (Cd)", "Lead (Pb)", "Arsenic (As)", "Zinc (Zn)", "Copper (Cu)"],
                ["Cadmium (Cd)"]
            )
            suspected_mps = st.selectbox(
                "Suspected Microplastic Type",
                ["None", "Polyethylene (PE)", "Polypropylene (PP)", "PET", "Polystyrene (PS)", "Biodegradable (PBAT)"]
            )
        
        # Predict button
        if st.button("🔍 Assess Contamination Risk", type="primary", use_container_width=True):
            # Create feature vector
            features = self._create_feature_vector(soil_ph, som, clay, cec)
            
            # Make predictions
            predictions = self._predict_contamination(features)
            
            # Display results
            self._display_results(predictions)
            
            # Remediation recommendation
            self._display_remediation_recommendation(predictions)
    
    def _upload_interface(self):
        """File upload interface for spectral data."""
        uploaded_file = st.file_uploader(
            "Upload Spectral Data (CSV format)",
            type=['csv'],
            help="Upload a CSV file containing spectral measurements (XRF, VIS-NIR, FTIR)"
        )
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"File loaded successfully! Shape: {df.shape}")
            
            # Display data preview
            st.markdown("#### Data Preview")
            st.dataframe(df.head())
            
            if st.button("🔍 Analyze", type="primary"):
                # Process spectral data
                predictions = self._process_spectral_data(df)
                self._display_results(predictions)
                self._display_remediation_recommendation(predictions)
        else:
            st.info("Please upload a CSV file with spectral data to begin analysis.")
    
    def _sample_data_interface(self):
        """Use sample data for demonstration."""
        st.markdown("#### 📊 Sample Data Analysis")
        st.info("Using pre-loaded sample data for demonstration purposes.")
        
        # Generate sample predictions
        sample_predictions = {
            'Cd': 3.2, 'Pb': 85.6, 'As': 12.4, 'Zn': 156.3, 'Cu': 42.1,
            'MP_count': 2450, 'MP_risk': 'Medium',
            'Risk_Index': 68.5, 'Risk_Level': 'Medium'
        }
        
        if st.button("🔍 Run Sample Analysis", type="primary"):
            self._display_results(sample_predictions)
            self._display_remediation_recommendation(sample_predictions)
    
    def _create_feature_vector(self, ph, som, clay, cec):
        """Create feature vector from manual inputs."""
        # In production, this would include spectral features
        # For demo, use soil properties as features
        return np.array([[ph, som, clay, cec]])
    
    def _predict_contamination(self, features):
        """Predict contamination levels using trained models."""
        # Placeholder predictions - in production, use actual models
        np.random.seed(42)
        
        predictions = {
            'Cd': np.random.uniform(0.5, 8.0),
            'Pb': np.random.uniform(20, 200),
            'As': np.random.uniform(2, 30),
            'Zn': np.random.uniform(50, 300),
            'Cu': np.random.uniform(10, 80),
            'MP_count': np.random.uniform(500, 5000),
            'MP_risk': np.random.choice(['Low', 'Medium', 'High'], p=[0.3, 0.5, 0.2])
        }
        
        # Calculate risk index
        hm_risk = sum([
            predictions['Cd'] / 5.0,   # Threshold 5 mg/kg
            predictions['Pb'] / 200.0,  # Threshold 200 mg/kg
            predictions['As'] / 20.0,   # Threshold 20 mg/kg
        ]) / 3 * 100
        
        mp_risk_factor = 1.0 if predictions['MP_risk'] == 'Low' else (1.5 if predictions['MP_risk'] == 'Medium' else 2.0)
        
        risk_index = min(100, hm_risk * (0.7 + 0.3 * mp_risk_factor))
        
        predictions['Risk_Index'] = risk_index
        if risk_index < 40:
            predictions['Risk_Level'] = 'Low'
        elif risk_index < 70:
            predictions['Risk_Level'] = 'Medium'
        else:
            predictions['Risk_Level'] = 'High'
        
        return predictions
    
    def _process_spectral_data(self, df):
        """Process uploaded spectral data and make predictions."""
        # Placeholder - in production, implement spectral preprocessing and model prediction
        return self._predict_contamination(None)
    
    def _display_results(self, predictions):
        """Display prediction results with visualizations."""
        st.markdown("---")
        st.markdown("## 📈 Assessment Results")
        
        # Risk level banner
        risk_level = predictions['Risk_Level']
        if risk_level == 'High':
            st.markdown('<div class="risk-high">⚠️ HIGH RISK: Immediate action recommended</div>', 
                       unsafe_allow_html=True)
        elif risk_level == 'Medium':
            st.markdown('<div class="risk-medium">🟡 MEDIUM RISK: Monitoring and mitigation recommended</div>', 
                       unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-low">✅ LOW RISK: Continue regular monitoring</div>', 
                       unsafe_allow_html=True)
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Risk Index", f"{predictions['Risk_Index']:.1f}", 
                     delta=None, delta_color="inverse")
        with col2:
            st.metric("Cd (mg/kg)", f"{predictions['Cd']:.2f}", 
                     delta=None, delta_color="inverse")
        with col3:
            st.metric("Pb (mg/kg)", f"{predictions['Pb']:.1f}", 
                     delta=None, delta_color="inverse")
        with col4:
            st.metric("MP Count (particles/kg)", f"{predictions['MP_count']:.0f}", 
                     delta=None, delta_color="inverse")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Heavy metals bar chart
            hm_data = {
                'Metal': ['Cd', 'Pb', 'As', 'Zn', 'Cu'],
                'Concentration (mg/kg)': [predictions['Cd'], predictions['Pb'], 
                                          predictions['As'], predictions['Zn'], predictions['Cu']],
                'Threshold': [5, 200, 20, 300, 100]
            }
            hm_df = pd.DataFrame(hm_data)
            
            fig = px.bar(hm_df, x='Metal', y='Concentration (mg/kg)', 
                        title='Heavy Metal Concentrations',
                        color='Concentration (mg/kg)',
                        color_continuous_scale='RdYlGn_r',
                        text='Concentration (mg/kg)')
            fig.add_scatter(x=hm_df['Metal'], y=hm_df['Threshold'], 
                          mode='lines+markers', name='Threshold', 
                          line=dict(color='red', dash='dash'))
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=predictions['Risk_Index'],
                title={'text': "Environmental Risk Index"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 40], 'color': "lightgreen"},
                        {'range': [40, 70], 'color': "orange"},
                        {'range': [70, 100], 'color': "salmon"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
        
        # Contaminant comparison
        st.markdown("#### 🧪 Contaminant Profile")
        contaminant_data = {
            'Contaminant': ['Cd', 'Pb', 'As', 'Microplastics'],
            'Level': [predictions['Cd']/5*100, predictions['Pb']/200*100, 
                     predictions['As']/20*100, 
                     100 if predictions['MP_risk'] == 'High' else (50 if predictions['MP_risk'] == 'Medium' else 20)],
            'Threshold': [100, 100, 100, 100]
        }
        contaminant_df = pd.DataFrame(contaminant_data)
        
        fig = px.bar(contaminant_df, x='Contaminant', y='Level',
                    title='Contaminant Levels (% of Threshold)',
                    color='Level', color_continuous_scale='RdYlGn_r',
                    range_y=[0, 150])
        fig.add_hline(y=100, line_dash="dash", line_color="red", 
                     annotation_text="Threshold")
        st.plotly_chart(fig, use_container_width=True)
    
    def _display_remediation_recommendation(self, predictions):
        """Display remediation recommendations based on predictions."""
        st.markdown("## 🌱 Remediation Recommendations")
        
        risk_level = predictions['Risk_Level']
        
        if risk_level == 'High':
            st.warning("### 🚨 Urgent Remediation Required")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Recommended Biochar**")
                st.info("🌾 Rice Husk Biochar (550°C pyrolysis)")
                st.markdown("- Dosage: 3-5% w/w")
                st.markdown("- Application: Incorporate into top 20 cm soil")
                st.markdown("- Expected Cd reduction: 70-80%")
            
            with col2:
                st.markdown("**Supplementary Measures**")
                st.info("🛠️ Integrated Approach")
                st.markdown("- Phytoremediation: Hyperaccumulators (Sedum alfredii)")
                st.markdown("- Soil washing for high Pb areas")
                st.markdown("- pH adjustment to 6.5-7.0")
                st.markdown("- Regular monitoring every 3 months")
        
        elif risk_level == 'Medium':
            st.info("### 🔔 Mitigation Recommended")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Recommended Biochar**")
                st.info("🌾 Rice Husk or Wood Chip Biochar (550°C)")
                st.markdown("- Dosage: 1-2% w/w")
                st.markdown("- Application: Surface incorporation")
                st.markdown("- Expected Cd reduction: 40-60%")
            
            with col2:
                st.markdown("**Management Practices**")
                st.info("🌿 Sustainable Management")
                st.markdown("- Crop rotation with low-accumulator plants")
                st.markdown("- Maintain organic matter >3%")
                st.markdown("- Monitor every 6 months")
        
        else:
            st.success("### ✅ Continue Good Practices")
            
            st.markdown("""
            **Preventive Measures:**
            - Maintain soil pH between 6.0-7.0
            - Regular organic matter addition
            - Avoid use of contaminated irrigation water
            - Monitor every 12 months
            """)
        
        # Biochar specification table
        st.markdown("### 📋 Recommended Biochar Specifications")
        biochar_specs = pd.DataFrame({
            'Parameter': ['Feedstock', 'Pyrolysis Temperature', 'Surface Area', 
                         'pH', 'Application Rate', 'Expected Efficiency'],
            'Value': ['Rice husk', '550°C', '>150 m²/g', '8.5-9.5', 
                     '1-5% w/w', '60-80%']
        })
        st.table(biochar_specs)
        
        # Download report button
        report = self._generate_report(predictions)
        st.download_button(
            label="📥 Download Full Report (CSV)",
            data=report,
            file_name="soil_contamination_report.csv",
            mime="text/csv"
        )
    
    def _generate_report(self, predictions):
        """Generate downloadable report."""
        report_data = {
            'Parameter': ['Risk Index', 'Risk Level', 'Cd (mg/kg)', 'Pb (mg/kg)', 
                         'As (mg/kg)', 'Zn (mg/kg)', 'Cu (mg/kg)', 'MP Count', 'MP Risk'],
            'Value': [predictions['Risk_Index'], predictions['Risk_Level'], 
                     predictions['Cd'], predictions['Pb'], predictions['As'],
                     predictions['Zn'], predictions['Cu'], predictions['MP_count'],
                     predictions['MP_risk']]
        }
        report_df = pd.DataFrame(report_data)
        return report_df.to_csv(index=False).encode('utf-8')


def run_dashboard():
    """Entry point for the Streamlit dashboard."""
    dashboard = SoilContaminationDashboard()
    dashboard.run()


if __name__ == "__main__":
    run_dashboard()