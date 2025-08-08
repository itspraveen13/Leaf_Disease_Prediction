import cv2
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import joblib

def extract_color_histogram(image, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

dataset_path = 'dataset/Train/'
data = []
labels = []

valid_classes = ['Healthy', 'Powdery', 'Rust']

# Initialize LabelEncoder
label_encoder = LabelEncoder()
label_encoder.fit(valid_classes)

# Loop over each class directory
for cls in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, cls)
    
    if not os.path.isdir(class_path):
        continue  # Skip if not a directory

    # Loop over each image file in the class directory
    for subdir, dirs, files in os.walk(class_path):
        for file in files:
            img_path = os.path.join(subdir, file)
            image = cv2.imread(img_path)
            if image is None:
                print(f"Failed to load image: {img_path}")  # Error handling
                continue
            features = extract_color_histogram(image)
            data.append(features)
            
            # Ensure label is one of the valid classes
            if cls in valid_classes:
                labels.append(cls)
            else:
                print(f"Invalid label: {cls}")  # Handle invalid labels

data = np.array(data)
labels = np.array(labels)

# Encode labels
labels_encoded = label_encoder.transform(labels)

# Save the data and labels
np.save('model/features.npy', data)
np.save('model/labels.npy', labels_encoded)

# Also save the label encoder for later use
joblib.dump(label_encoder, 'model/label_encoder.pkl')

print(f"Feature extraction complete. Data saved to 'model/features.npy' and labels to 'model/labels.npy'.")
