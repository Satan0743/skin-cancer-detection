from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from improved_model import predict_image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

UPLOAD_FOLDER = 'static/uploads/'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.secret_key = '1a2b3c4d5e'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Classes - Update to match the training data directory structure
class_names = ['benign', 'malignant']  # Make sure this matches your training data folder names
img_height = 224
img_width = 224

# Load the skin cancer model
model = tf.keras.models.load_model('Project/SkinCancer.h5')

# Load pre-trained MobileNetV2 for general image classification
general_model = MobileNetV2(weights='imagenet')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_width, img_height))
    img_array = np.array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

def is_valid_image(image_path):
    """
    Basic validation to ensure the image is valid and can be processed
    """
    try:
        # Try to open and resize the image
        img = Image.open(image_path).convert("RGB")
        img = img.resize((img_width, img_height))
        
        # Check image dimensions
        if img.size[0] < 50 or img.size[1] < 50:
            return False, "Image is too small"
            
        # Check if image is mostly one color (which might indicate a non-skin image)
        img_array = np.array(img)
        unique_colors = np.unique(img_array.reshape(-1, img_array.shape[2]), axis=0)
        if len(unique_colors) < 10:  # If there are very few unique colors
            return False, "Image appears to be too uniform"
            
        return True, "Valid image"
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return False, "Error processing image"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/home1')
def home1():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/doctors')
def doctors():
    return render_template('doctors.html')

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        flash('No image selected for uploading')
        return redirect(request.url)

    if file and allowed_file(file.filename):
        # Ensure the upload directory exists
        upload_dir = os.path.join(app.root_path, app.config['UPLOAD_FOLDER'])
        os.makedirs(upload_dir, exist_ok=True)
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(upload_dir, filename)
        
        try:
            # Save the file
            file.save(filepath)
            
            # Basic image validation
            is_valid, message = is_valid_image(filepath)
            if not is_valid:
                return render_template('ressult.html', 
                                    filename=filename, 
                                    res=2,  # Indicating invalid image type
                                    aclass=message,
                                    ascore=0)

            # Get prediction using the skin cancer model
            predicted_class, confidence, probabilities = predict_image(model, filepath, class_names)
            
            # Debug information
            print("\n=== Prediction Details ===")
            print(f"Raw probabilities: {probabilities}")
            print(f"Benign probability: {probabilities[0]:.4f}")
            print(f"Malignant probability: {probabilities[1]:.4f}")
            print(f"Predicted class: {predicted_class}")
            print(f"Confidence: {confidence}%")
            print("========================\n")
            
            # Check if the prediction is reliable
            if confidence < 60:  # Lowered threshold to allow more predictions
                predicted_class = "uncertain"
                confidence = 0

            return render_template('ressult.html', 
                                filename=filename, 
                                res=1,  # Indicating valid prediction
                                aclass=predicted_class, 
                                ascore=confidence)
        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            flash('Error processing the image. Please try another image.')
            return redirect(request.url)
    
    else:
        flash('Allowed image types are - png, jpg, jpeg, gif')
        return redirect(request.url)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
