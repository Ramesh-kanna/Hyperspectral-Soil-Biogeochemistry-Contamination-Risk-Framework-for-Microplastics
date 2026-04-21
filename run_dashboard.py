"""
Launch script for the Streamlit dashboard.
"""

import os
import sys
import subprocess


def run_dashboard():
    """
    Launch the Streamlit dashboard.
    """
    dashboard_path = os.path.join(os.path.dirname(__file__), 'src', 'gui.py')
    
    if not os.path.exists(dashboard_path):
        print(f"Error: Dashboard file not found at {dashboard_path}")
        print("Make sure you're running this script from the project root directory.")
        sys.exit(1)
    
    print("Starting Soil Contamination Risk Assessment Dashboard...")
    print("The dashboard will open in your browser shortly.")
    print("If it doesn't open automatically, navigate to http://localhost:8501")
    
    subprocess.run(["streamlit", "run", dashboard_path])


if __name__ == "__main__":
    run_dashboard()