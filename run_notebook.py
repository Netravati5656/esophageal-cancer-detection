"""
Run this to start Jupyter Notebook for the project
"""

import subprocess
import sys
import os

def start_jupyter():
    """Start Jupyter Notebook in the project directory"""
    
    try:
        # Change to project directory
        os.chdir(r"c:\Users\Tejashwini\Documents\mini project")
        
        print("Starting Jupyter Notebook...")
        print("The notebook will open in your default browser")
        print("Press Ctrl+C to stop the server when done")
        
        # Start Jupyter Notebook
        subprocess.run([sys.executable, "-m", "jupyter", "notebook"])
        
    except Exception as e:
        print(f"Error starting Jupyter: {e}")
        print("Make sure Jupyter is installed: pip install jupyter")

if __name__ == "__main__":
    start_jupyter()