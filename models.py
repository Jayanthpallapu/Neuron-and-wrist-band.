"""
================================================================================
EEG EMOTION RECOGNITION: MODELS
================================================================================
This module implements the core classification engine featuring five algorithms:
1. KNN: K-Nearest Neighbors.
2. SVM: Support Vector Machine (RBF Kernel).
3. DT:  Decision Tree.
4. RF:  Random Forest (Ensemble).
5. CNN: Convolutional Neural Network.

Environmental Fallbacks:
- If TensorFlow/Keras is missing, it falls back to PyTorch.
- If both are missing, it uses a lightweight 'NumpyCNN' for demonstration.
================================================================================
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import logging

import logging

# Check for TensorFlow
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not found.")

# Check for PyTorch (fallback for CNN)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception as e:
    TORCH_AVAILABLE = False
    print(f"Warning: PyTorch not available ({e})")

class TorchCNN(nn.Module):
    def __init__(self, input_size, n_classes):
        super(TorchCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * ((input_size - 2) // 2), 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, n_classes)
        self.n_classes = n_classes

    def forward(self, x):
        x = x.unsqueeze(1) # Add channel dim
        x = self.relu(self.conv1(x))
        x = self.maxpool(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        # Note: Softmax is usually handled by CrossEntropyLoss in Torch
        return x

class NumpyCNN:
    """
    A simple CNN implementation using only NumPy for environments where
    TensorFlow or PyTorch cannot be installed.
    """
    def __init__(self, input_size, n_classes):
        self.n_classes = n_classes
        # Initialize weights
        self.conv_weight = np.random.randn(32, 1, 3) * 0.1
        self.conv_bias = np.zeros((32, 1))
        # Flattened size after conv(stride 1) and pool(stride 2)
        self.flat_size = 32 * ((input_size - 2) // 2)
        self.fc_weight = np.random.randn(64, self.flat_size) * 0.1
        self.out_weight = np.random.randn(n_classes, 64) * 0.1
        
    def forward(self, x):
        # x shape: (batch, input_size)
        batch_size = x.shape[0]
        out = []
        for i in range(batch_size):
            features = []
            for f in range(32):
                conv = np.correlate(x[i], self.conv_weight[f, 0, :], mode='valid')
                conv = np.maximum(0, conv)
                pool = conv[::2]
                features.extend(pool)
            
            h1 = np.maximum(0, self.fc_weight @ np.array(features))
            logits = self.out_weight @ h1
            # Softmax
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)
            out.append(probs)
        return np.array(out)

    def train_mock(self, X, y):
        # Mock training (just keep random weights for demo)
        print("Running NumpyCNN mock training...")
        pass

class EmotionModels:
    """
    Implementation of KNN, SVM, DT, RF and CNN for EEG classification.
    """
    
    def __init__(self):
        self.models = {
            'KNN': KNeighborsClassifier(),
            'SVM': SVC(probability=True),
            'DT': DecisionTreeClassifier(),
            'RF': RandomForestClassifier()
        }
        self.best_params = {}

    def train_ml_models(self, X_train, y_train):
        """
        Trains the traditional ML models.
        """
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)

    def build_cnn(self, input_shape, n_classes):
        """
        Builds a CNN (prefers TensorFlow, falls back to PyTorch, then NumPy).
        """
        if TF_AVAILABLE:
            model = models.Sequential([
                layers.Reshape((input_shape, 1), input_shape=(input_shape,)),
                layers.Conv1D(32, 3, activation='relu'),
                layers.MaxPooling1D(2),
                layers.Flatten(),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(n_classes, activation='softmax' if n_classes > 1 else 'sigmoid')
            ])
            loss = 'sparse_categorical_crossentropy' if n_classes > 1 else 'binary_crossentropy'
            model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
            return model, "TF"
        elif TORCH_AVAILABLE:
            model = TorchCNN(input_shape, n_classes)
            return model, "TORCH"
        else:
            print("Using NumpyCNN fallback due to environmental limitations.")
            model = NumpyCNN(input_shape, n_classes)
            return model, "NUMPY"

    def predict_all(self, X_test):
        """
        Returns predictions from all available models.
        """
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X_test)
        return predictions



if __name__ == "__main__":
    # Test with dummy data
    X = np.random.rand(100, 160) # 32 channels * 5 bands
    y = np.random.randint(0, 2, 100)
    
    trainer = EmotionModels()
    trainer.train_ml_models(X, y)
    preds = trainer.predict_all(X)
    print("Predictions from RF:", preds['RF'][:5])
    
    if TF_AVAILABLE:
        cnn = trainer.build_cnn(X.shape[1], 1)
        print("CNN Model Summary:")
        cnn.summary()
