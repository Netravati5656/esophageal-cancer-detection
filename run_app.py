"""
Run script for EsoCancer AI Web Application
"""

import os
import sys
from app import app

if __name__ == '__main__':
    # Set environment variables
    os.environ['FLASK_APP'] = 'app.py'
    os.environ['FLASK_ENV'] = 'development'
    
    print("=" * 60)
    print("EsoCancer AI - Web Application Starting...")
    print("=" * 60)
    print("AI-Powered Esophageal Adenocarcinoma Detection")
    print("Access the application at: http://localhost:5000")
    print("=" * 60)
    print()
    
    # Run the Flask application
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )