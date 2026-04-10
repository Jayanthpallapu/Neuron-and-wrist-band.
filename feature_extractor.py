"""
================================================================================
EEG EMOTION RECOGNITION: FEATURE EXTRACTOR
================================================================================
This module performs spectral analysis on raw EEG signals using the Fast Fourier 
Transform (FFT). Specifically, it implements the Welch method to calculate:

1. Power Spectral Density (PSD) for each channel.
2. Average Power for standardized brain frequency bands:
   - Delta (0.5-4 Hz)
   - Theta (4-8 Hz)
   - Alpha (8-13 Hz)
   - Beta  (13-30 Hz)
   - Gamma (30-45 Hz)

Output: A flattened feature vector used as input for ML and CNN models.
================================================================================
"""
import numpy as np
from scipy import signal

class EEGFeatureExtractor:
    """
    Extracts frequency-domain features from EEG signals using FFT/PSD.
    """
    
    def __init__(self, fs=128):
        self.fs = fs
        self.bands = {
            'Delta': (0.5, 4),
            'Theta': (4, 8),
            'Alpha': (8, 13),
            'Beta': (13, 30),
            'Gamma': (30, 45)
        }

    def extract_band_power(self, data):
        """
        Calculates the Average Band Power for each frequency band.
        Data shape: (Trials, Channels, TimeSteps)
        Returns: (Trials, Channels * 5) feature vector
        """
        n_trials, n_channels, n_samples = data.shape
        features = []
        
        print("Extracting FFT-based frequency features...")
        
        for i in range(n_trials):
            trial_features = []
            for j in range(n_channels):
                # Calculate PSD using Welch's method (FFT based)
                freqs, psd = signal.welch(data[i, j, :], self.fs, nperseg=self.fs*1)
                
                chan_band_powers = []
                for band, (low, high) in self.bands.items():
                    # Find indices corresponding to freq band
                    idx_band = np.logical_and(freqs >= low, freqs <= high)
                    # Average power in the band
                    bp = np.mean(psd[idx_band])
                    chan_band_powers.append(bp)
                
                trial_features.extend(chan_band_powers)
            features.append(trial_features)
            
        return np.array(features)

    def normalize_features(self, features):
        """
        Z-score normalization.
        """
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        # Avoid division by zero
        std[std == 0] = 1.0
        return (features - mean) / std

if __name__ == "__main__":
    from data_handler import EEGDataHandler
    handler = EEGDataHandler()
    data, labels, subjects = handler.generate_synthetic_data()
    
    extractor = EEGFeatureExtractor()
    features = extractor.extract_band_power(data)
    norm_features = extractor.normalize_features(features)
    
    print(f"Features shape: {features.shape}") # (Trials, Channels * 5)
    print(f"Sample normalized features: {norm_features[0, :5]}")
