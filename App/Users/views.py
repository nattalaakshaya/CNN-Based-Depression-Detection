import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pandas as pd
import joblib
from django.shortcuts import render
from django.http import JsonResponse
from .models import Prediction
from datetime import datetime

# Load the saved model and scaler
model_path = "model/hybrid_cnn_lstm_model.h5"
model = tf.keras.models.load_model(model_path)

scaler_path = "model/scaler.pkl"
scaler = joblib.load(scaler_path)

# Class labels
class_labels = {
    0: "Addictive disorder",
    1: "Anxiety disorder",
    2: "Healthy control",
    3: "Mood disorder",
    4: "Obsessive compulsive disorder",
    5: "Schizophrenia",
    6: "Trauma and stress related disorder"
}

# Create your views here.
def userhome(request):
    user = request.user
    return render(request, 'User/userhome.html', {'user':user})

def userpredict(request):
    if request.method == "POST":
        input_string = request.POST.get("input_data")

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
        predicted_class = class_labels[np.argmax(predictions[0])]

        # Save the prediction to the database
        Prediction.objects.create(
            input_data=input_string,
            predicted_class=predicted_class,
            predicted_at=datetime.now()
        )

        return render(request, 'user/userpredict.html', {"prediction": predicted_class, "input_data": input_string})

    return render(request, 'user/userpredict.html')