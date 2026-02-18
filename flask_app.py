from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import tensorflow as tf
import numpy as np
import cv2
import os
import sqlite3
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.secret_key = 'your-secret-key-change-in-production'

# Initialize database
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

# Load model (create a dummy model for demo)
def create_model():
    try:
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
        from tensorflow.keras.models import Model
        
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        predictions = Dense(2, activation='softmax')(x)
        model = Model(inputs=base_model.input, outputs=predictions)
        return model
    except:
        return None

model = create_model()

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,))
    user = c.fetchone()
    conn.close()
    
    if user and check_password_hash(user[1], password):
        session['user_id'] = user[0]
        session['username'] = username
        flash('Login successful!', 'success')
        return redirect(url_for('dashboard'))
    else:
        flash('Invalid username or password!', 'error')
        return redirect(url_for('index'))

@app.route('/register', methods=['POST'])
def register():
    username = request.form['username']
    email = request.form['email']
    password = request.form['password']
    
    if len(password) < 6:
        flash('Password must be at least 6 characters long!', 'error')
        return redirect(url_for('index'))
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Check if username or email already exists
    c.execute('SELECT id FROM users WHERE username = ? OR email = ?', (username, email))
    if c.fetchone():
        flash('Username or email already exists!', 'error')
        conn.close()
        return redirect(url_for('index'))
    
    # Create new user
    password_hash = generate_password_hash(password)
    c.execute('INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
              (username, email, password_hash))
    conn.commit()
    conn.close()
    
    flash('Registration successful! Please login.', 'success')
    return redirect(url_for('index'))

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=session.get('username'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict_page():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No image file selected!', 'error')
            return redirect(url_for('predict_page'))
        
        file = request.files['image']
        if file.filename == '':
            flash('No image file selected!', 'error')
            return redirect(url_for('predict_page'))
        
        if file:
            # Save file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Simulate prediction
            prediction = np.random.choice(['Normal', 'Adenocarcinoma'])
            confidence = np.random.uniform(0.75, 0.95)
            
            from datetime import datetime
            analysis_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            return render_template('result.html', 
                                 prediction=prediction, 
                                 confidence=confidence,
                                 filename=filename,
                                 analysis_date=analysis_date,
                                 username=session.get('username'))
    
    return render_template('predict.html', username=session.get('username'))

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == '__main__':
    os.makedirs('static/uploads', exist_ok=True)
    print("=" * 60)
    print("EsoCancer AI - Web Application Starting...")
    print("=" * 60)
    print("AI-Powered Esophageal Adenocarcinoma Detection")
    print("Access the application at: http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)