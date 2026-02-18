# EsoCancer AI - Web Application

## 🏥 AI-Powered Esophageal Adenocarcinoma Detection System

A comprehensive web application for medical image analysis using advanced machine learning techniques.

## 🚀 Quick Start

### Method 1: Using Batch File (Windows)
1. Double-click `start_server.bat`
2. Wait for the server to start
3. Open your browser and go to: **http://localhost:5000**

### Method 2: Using Command Line
1. Open Command Prompt or PowerShell
2. Navigate to the project directory:
   ```cmd
   cd "C:\Users\Tejashwini\Documents\mini project"
   ```
3. Run the application:
   ```cmd
   python run_app.py
   ```
4. Open your browser and visit: **http://localhost:5000**

### Method 3: Using Python directly
```cmd
python app.py
```

## 🌐 Access URLs

Once the server is running, you can access the application at:

- **Local Access:** http://localhost:5000
- **Network Access:** http://127.0.0.1:5000
- **LAN Access:** http://[YOUR_IP]:5000 (if accessible from other devices)

## 📱 Application Features

### 🏠 Home Page
- **URL:** http://localhost:5000/
- Modern landing page with login/register functionality
- Features overview and statistics

### 🔐 Authentication
- **Register:** Click "Register" button on home page
- **Login:** Click "Login" button on home page
- Secure user authentication with password hashing

### 📊 Dashboard
- **URL:** http://localhost:5000/dashboard (after login)
- User statistics and analysis history
- Quick access to new predictions

### 🔬 AI Prediction
- **URL:** http://localhost:5000/predict (after login)
- Drag & drop image upload
- Real-time AI analysis
- Detailed results with confidence scores

### ℹ️ About Page
- **URL:** http://localhost:5000/about
- Technology information and team details

### 📞 Contact Page
- **URL:** http://localhost:5000/contact
- Contact form and information

## 🛠️ Installation Requirements

Install required packages:
```cmd
pip install Flask Werkzeug Pillow numpy tensorflow scikit-learn pandas matplotlib seaborn
```

Or install from requirements:
```cmd
pip install -r requirements_web.txt
```

## 🔧 Configuration

### Default Settings
- **Host:** 0.0.0.0 (accessible from all interfaces)
- **Port:** 5000
- **Debug Mode:** Enabled (for development)

### Custom Configuration
Edit `run_app.py` to change settings:
```python
app.run(
    host='localhost',  # Change to 'localhost' for local-only access
    port=8080,         # Change port if 5000 is busy
    debug=False        # Set to False for production
)
```

## 🌍 Network Access

### Local Network Access
1. Find your computer's IP address:
   ```cmd
   ipconfig
   ```
2. Look for "IPv4 Address" (e.g., 192.168.1.100)
3. Share this URL with others on your network:
   ```
   http://192.168.1.100:5000
   ```

### Port Forwarding (Internet Access)
1. Configure your router to forward port 5000
2. Use your public IP address
3. **Security Warning:** Only do this for testing, not production

## 🔒 Security Notes

- Change the secret key in `app.py` before production use
- The current setup is for development/testing only
- For production, use a proper WSGI server like Gunicorn

## 📁 Project Structure

```
mini project/
├── app.py                 # Main Flask application
├── run_app.py            # Application runner
├── start_server.bat      # Windows batch file to start server
├── requirements_web.txt  # Web dependencies
├── users.db             # SQLite database (created automatically)
├── templates/           # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── result.html
│   ├── about.html
│   └── contact.html
├── static/              # Static files
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── uploads/         # Uploaded images
└── [ML model files]     # Your existing ML components
```

## 🐛 Troubleshooting

### Port Already in Use
If port 5000 is busy, change the port in `run_app.py`:
```python
app.run(port=8080)  # Use different port
```

### Permission Errors
Run Command Prompt as Administrator if you encounter permission issues.

### Database Issues
Delete `users.db` file to reset the database (you'll lose user data).

### Template Errors
Ensure all template files are in the `templates/` directory.

## 📞 Support

If you encounter issues:
1. Check the console output for error messages
2. Ensure all required packages are installed
3. Verify file permissions and paths
4. Check if the port is available

## 🎯 Next Steps

1. **Start the server** using one of the methods above
2. **Register a new account** on the home page
3. **Upload medical images** for AI analysis
4. **View results** and download reports
5. **Explore the dashboard** for analysis history

---

**Ready to start?** Run `start_server.bat` or `python run_app.py` and visit **http://localhost:5000**!