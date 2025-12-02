import pickle
import numpy as np

# Load model dan scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

def predict(input_data):
    # Scale input data
    input_scaled = scaler.transform(input_data)
    # Predict
    prediction = model.predict(input_scaled)
    return prediction