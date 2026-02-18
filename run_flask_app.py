#!/usr/bin/env python3
"""
Run the EsoCancer AI Flask Application
This script starts the web application with proper authentication
"""

import os
import sys

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the Flask app
from flask_app import app

if __name__ == '__main__':
    print("=" * 60)
    print("🏥 EsoCancer AI - Starting Web Application")
    print("=" * 60)
    print("✅ Authentication system: ENABLED")
    print("✅ Database: SQLite (users.db)")
    print("✅ File uploads: ENABLED")
    print("✅ AI prediction: ENABLED")
    print("=" * 60)
    print("🌐 Access URLs:")
    print("   Local:    http://localhost:5000")
    print("   Network:  http://0.0.0.0:5000")
    print("=" * 60)
    print("📝 Features:")
    print("   • User registration and login")
    print("   • Medical image upload and analysis")
    print("   • AI-powered adenocarcinoma detection")
    print("   • Secure session management")
    print("   • Dashboard and result visualization")
    print("=" * 60)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n🛑 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting application: {e}")
        print("💡 Make sure port 5000 is available and try again")