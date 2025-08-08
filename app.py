import numpy as np
import cv2
import joblib
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import base64

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# Load the trained model and label encoder
model = joblib.load('model/leaf_disease_rf_model.pkl')
label_encoder = joblib.load('model/label_encoder.pkl')

# Define the class names and solutions
class_names = label_encoder.classes_  # Get class names from the label encoder
solutions = {
    'Healthy': 'Your plant is healthy! No action is needed. Continue to provide regular care, including proper watering, sunlight, and occasional fertilization to maintain its health :).',
    'Powdery': 'Your plant is affected by Powdery Mildew. To manage this disease, remove the infected leaves and ensure proper air circulation around the plant. Apply a fungicide specifically for Powdery Mildew and avoid overhead watering to keep the leaves dry.',
    'Rust': 'Your plant is showing signs of Rust disease. Remove and destroy the affected leaves. Avoid wetting the foliage during watering and improve air circulation. Apply a fungicide that is effective against Rust, and ensure that the plant is not overcrowded.'
}

# Function to extract features from image
def extract_color_histogram(image, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Load and process the image
            image = cv2.imread(filepath)
            features = extract_color_histogram(image)
            features = features.reshape(1, -1)

            # Make a prediction
            predicted_class = model.predict(features)
            predicted_label = label_encoder.inverse_transform(predicted_class)[0]

            # Get the suggested solution
            solution = solutions.get(predicted_label, "Sorry:( , No solution available. We will update soon!")
            print("Label Encoder Classes:", class_names)

            # Prepare image for display in HTML
            _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            img_str = base64.b64encode(buffer).decode('utf-8')

            return render_template('result.html', prediction=predicted_label, solution=solution, img_str=img_str)

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
