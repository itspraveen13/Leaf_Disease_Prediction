import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Define paths
features_path = 'model/features.npy'
labels_path = 'model/labels.npy'

# Check if files exist
if not os.path.isfile(features_path):
    raise FileNotFoundError(f"File not found: {features_path}")
if not os.path.isfile(labels_path):
    raise FileNotFoundError(f"File not found: {labels_path}")

# Load the data
data = np.load(features_path)
labels = np.load(labels_path)

# Load the label encoder
label_encoder = joblib.load('model/label_encoder.pkl')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# Initialize the RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred) * 100  # Convert to percentage
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)

print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:\n", report)

# Save the model
joblib.dump(model, 'model/leaf_disease_rf_model.pkl')

print("Model training complete. Model saved to 'model/leaf_disease_rf_model.pkl'.")
