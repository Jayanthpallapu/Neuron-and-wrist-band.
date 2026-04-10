"""
================================================================================
EEG EMOTION RECOGNITION: EVALUATOR
================================================================================
This module ensures the scientific integrity of the experimental results through:
1. Performance Metrics: Accuracy, F1-Score, and Confusion Matrix.
2. Data Drift Detection: Uses the Kolmogorov-Smirnov (KS) test to detect 
   distribution shifts between training and test sets.
3. Data Leakage Prevention: Formally checks for subject overlap between sets.
4. Statistical Significance: Implements paired t-tests to compare models.
================================================================================
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.stats import ks_2samp, ttest_rel
import matplotlib.pyplot as plt
import seaborn as sns

class EEGEvaluator:
    """
    Evaluates models for accuracy, data drift, leakage, and statistical significance.
    """
    
    def __init__(self):
        self.results = {}
        self.stage_names = {
            0: 'Deep Sleep',
            1: 'Drowsy',
            2: 'Relaxed',
            3: 'Calm Alert',
            4: 'High Focus',
            5: 'Stress',
            6: 'Peak Flow'
        }
        
    def evaluate_performance(self, y_true, y_preds_dict):
        """
        Calculates accuracy and F1-score for all models.
        """
        perf = {}
        for name, y_pred in y_preds_dict.items():
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='weighted')
            perf[name] = {'Accuracy': acc, 'F1-Score': f1}
        return perf

    def check_data_drift(self, X_train, X_test, threshold=0.05):
        """
        Detects data drift using Kolmogorov-Smirnov test on each feature.
        If p-value < threshold, drift is detected.
        """
        drift_results = []
        for i in range(X_train.shape[1]):
            stat, p_val = ks_2samp(X_train[:, i], X_test[:, i])
            if p_val < threshold:
                drift_results.append(i)
        
        drift_pct = (len(drift_results) / X_train.shape[1]) * 100
        return drift_pct, drift_results

    def check_data_leakage(self, subs_train, subs_test):
        """
        Ensures no subject overlap between train and test sets.
        """
        train_unique = set(subs_train)
        test_unique = set(subs_test)
        overlap = train_unique.intersection(test_unique)
        
        return len(overlap) > 0, overlap

    def hypothesis_testing(self, model_a_scores, model_b_scores):
        """
        Performs a paired t-test to compare two models' performance across folds.
        """
        t_stat, p_val = ttest_rel(model_a_scores, model_b_scores)
        return t_stat, p_val

    def plot_results(self, perf_dict):
        """
        Saves a comparison plot of model accuracies.
        """
        df = pd.DataFrame(perf_dict).T
        plt.figure(figsize=(10, 6))
        sns.barplot(x=df.index, y='Accuracy', data=df, palette='viridis')
        plt.title('EEG Emotion Classification: Model Accuracy Comparison')
        plt.ylim(0, 1.0)
        plt.savefig('d:/Ml Model/accuracy_comparison.png')
        print("Accuracy plot saved to d:/Ml Model/accuracy_comparison.png")

if __name__ == "__main__":
    # Test
    evaluator = EEGEvaluator()
    y_true = [0, 1, 0, 1]
    y_preds = {'KNN': [0, 0, 0, 1], 'RF': [0, 1, 0, 1]}
    print(evaluator.evaluate_performance(y_true, y_preds))
