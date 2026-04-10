"""
================================================================================
EEG MENTAL STATE: LIVE PREDICTOR
================================================================================
This script allows you to manually input frequency band powers and get an 
instant prediction of the mental state stage.

Usage: Run 'python predict_live.py' and enter values for Delta, Theta, etc.
================================================================================
"""
import joblib
import numpy as np
import sys

# Descriptive mapping of the 7 stages
STAGE_NAMES = {
    0: 'Deep Sleep (Delta Dominant)',
    1: 'Drowsy/Dreamy (Theta Dominant)',
    2: 'Relaxed/Meditative (Alpha Dominant)',
    3: 'Calm Alert (Low Beta Dominant)',
    4: 'High Focus (Mid Beta Dominant)',
    5: 'Stress/Anxiety (High Beta Dominant)',
    6: 'Peak Flow/Processing (Gamma Dominant)'
}

def load_trained_model():
    """Loads the pre-trained EEG model from disk."""
    try:
        model = joblib.load('eeg_model.joblib')
        return model
    except FileNotFoundError:
        print("Error: 'eeg_model.joblib' not found. Please run 'python main.py' first to train the model.")
        sys.exit(1)

def get_live_prediction():
    model = load_trained_model()
    
    print("\n" + "="*50)
    print(" EEG MENTAL STATE PREDICTOR (7 STAGES)")
    print("="*50)
    print("Please enter the power values for each band (typically 0.0 to 10.0):")
    
    try:
        delta = float(input("1. Delta (0.5-4 Hz): "))
        theta = float(input("2. Theta (4-8 Hz): "))
        alpha = float(input("3. Alpha (8-13 Hz): "))
        beta  = float(input("4. Beta (13-30 Hz): "))
        gamma = float(input("5. Gamma (30-45 Hz): "))
        
        # Prepare feature vector (must match training dimensions)
        # Our model trained on (Channels * 5) = 160 features (32 channels * 5 bands)
        # For this simple predictor, we will broadcast the user input across all channels
        # to simulate a uniform brain state.
        
        input_data = []
        for ch in range(32):
            input_data.extend([delta, theta, alpha, beta, gamma])
        
        input_array = np.array(input_data).reshape(1, -1)
        
        # Predict
        prediction = model.predict(input_array)[0]
        state_name = STAGE_NAMES.get(prediction, "Unknown State")
        
        print("\n" + "*"*50)
        print(f" RESULT: {state_name}")
        print("*"*50 + "\n")
        
    except ValueError:
        print("\nInvalid input. Please enter numerical values.")

if __name__ == "__main__":
    while True:
        get_live_prediction()
        cont = input("Predict another state? (y/n): ").lower()
        if cont != 'y':
            break
