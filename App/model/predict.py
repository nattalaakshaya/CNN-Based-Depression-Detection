import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pandas as pd
import joblib

# Load the saved model
model_path = "hybrid_cnn_lstm_model.h5"
model = tf.keras.models.load_model(model_path)

# Load the saved scaler
scaler_path = "scaler.pkl"
scaler = joblib.load(scaler_path)

# New input format (comma-separated string)
input_string = "10.962617,11.575814,10.228996,11.986876,10.576956,11.630293,12.276912,12.071528,4.004268,12.969486,24.816999,8.838428,12.630783,11.517496,27.63914"

# Convert the input string to a list of floats
input_data = list(map(float, input_string.split(',')))

# Convert the input data to DataFrame
input_df = pd.DataFrame([input_data], columns=[
    'AB.D.beta.g.F8', 'AB.D.beta.f.F4', 'AB.D.beta.a.FP1', 'AB.D.beta.k.C4',
    'AB.D.beta.b.FP2', 'AB.D.beta.j.Cz', 'AB.D.beta.d.F3', 'AB.D.beta.e.Fz',
    'AB.A.delta.r.O1', 'AB.D.beta.i.C3', 'AB.D.beta.l.T4', 'AB.A.delta.q.T6',
    'AB.D.beta.c.F7', 'COH.A.delta.b.FP2.e.Fz', 'COH.D.beta.h.T3.j.Cz'
])

# Standardize the input data
input_scaled = scaler.transform(input_df)

# Reshape the input data for prediction
input_reshaped = input_scaled.reshape(input_scaled.shape[0], input_scaled.shape[1], 1)

# Make predictions
predictions = model.predict(input_reshaped)

# Decode predictions to class labels
class_labels = {
    0: "Addictive disorder",
    1: "Anxiety disorder",
    2: "Healthy control",
    3: "Mood disorder",
    4: "Obsessive compulsive disorder",
    5: "Schizophrenia",
    6: "Trauma and stress related disorder"
}

predicted_classes = [class_labels[np.argmax(pred)] for pred in predictions]

# Display predictions
for i, prediction in enumerate(predicted_classes):
    print(f"Sample {i+1}: {prediction}")
