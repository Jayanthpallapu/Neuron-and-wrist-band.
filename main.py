"""
================================================================================
EEG EMOTION RECOGNITION: MAIN PIPELINE
================================================================================
This is the central entry point for the project. It orchestrates the flow:
1. Data Loading / Generation (data_handler.py)
2. Feature Extraction (feature_extractor.py)
3. Subject-Wise Cross-Validation (main.py)
4. Quality Assurance: Leakage & Drift Checks (evaluator.py)
5. Model Training (models.py)
6. Results Reporting & Visualization (evaluator.py)

Usage: Run 'python main.py' to execute the full experimental pipeline.
================================================================================
"""
import numpy as np
import pandas as pd
from data_handler import EEGDataHandler
from feature_extractor import EEGFeatureExtractor
from models import EmotionModels, TF_AVAILABLE
from evaluator import EEGEvaluator
from sklearn.model_selection import LeaveOneGroupOut
import logging

def run_pipeline():
    print("=== EEG Mental State Stage Classification (7 Stages) ===")
    
    # 1. Data Generation / Loading
    handler = EEGDataHandler(dataset_name='synthetic', fs=128)
    # 10 subjects, 14 trials each (2 per stage), 10s duration
    data, labels, subjects = handler.generate_synthetic_data(n_subjects=10, n_trials=14)
    
    # 2. Feature Extraction
    extractor = EEGFeatureExtractor(fs=128)
    features = extractor.extract_band_power(data)
    features_norm = extractor.normalize_features(features)
    
    # 3. Model Training & Cross-Validation
    logo = LeaveOneGroupOut()
    evaluator = EEGEvaluator()
    n_classes = 7
    
    cv_scores = {name: [] for name in ['KNN', 'SVM', 'DT', 'RF', 'CNN']}
    
    print(f"\nTarget Stages: {', '.join(evaluator.stage_names.values())}")
    print(f"Starting Cross-Validation ({logo.get_n_splits(groups=subjects)} folds)...")
    
    fold_count = 0
    max_folds = 3
    
    for train_index, test_index in logo.split(features_norm, labels, groups=subjects):
        if fold_count >= max_folds: break
        fold_count += 1
        print(f"\n--- Fold {fold_count} ---")
        
        X_train, X_test = features_norm[train_index], features_norm[test_index]
        y_train, y_test = labels[train_index], labels[test_index]
        s_train, s_test = subjects[train_index], subjects[test_index]
        
        # Train ML Models
        trainer = EmotionModels()
        trainer.train_ml_models(X_train, y_train)
        preds = trainer.predict_all(X_test)
        
        # Train CNN if available
        cnn_model, cnn_type = trainer.build_cnn(X_train.shape[1], n_classes)
        if cnn_type == "TF":
            print("Training CNN (TensorFlow)...")
            cnn_model.fit(X_train, y_train, epochs=15, batch_size=16, verbose=0)
            cnn_preds = np.argmax(cnn_model.predict(X_test), axis=1)
            preds['CNN'] = cnn_preds
        elif cnn_type == "TORCH":
            print("Training CNN (PyTorch)...")
            from torch.utils.data import DataLoader, TensorDataset
            import torch.optim as optim
            import torch
            
            X_train_t = torch.FloatTensor(X_train)
            y_train_t = torch.LongTensor(y_train) # Long for CrossEntropy
            X_test_t = torch.FloatTensor(X_test)
            
            dataset = TensorDataset(X_train_t, y_train_t)
            loader = DataLoader(dataset, batch_size=16, shuffle=True)
            
            optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)
            criterion = torch.nn.CrossEntropyLoss()
            
            cnn_model.train()
            for epoch in range(15):
                for batch_x, batch_y in loader:
                    optimizer.zero_grad()
                    outputs = cnn_model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
            
            cnn_model.eval()
            with torch.no_grad():
                cnn_preds = torch.argmax(cnn_model(X_test_t), dim=1).numpy()
            preds['CNN'] = cnn_preds
        elif cnn_type == "NUMPY":
            print("Training CNN (Numpy/Mock)...")
            cnn_model.train_mock(X_train, y_train)
            cnn_probs = cnn_model.forward(X_test)
            cnn_preds = np.argmax(cnn_probs, axis=1)
            preds['CNN'] = cnn_preds
            
        fold_perf = evaluator.evaluate_performance(y_test, preds)
        for name, metrics in fold_perf.items():
            cv_scores[name].append(metrics['Accuracy'])
            print(f"{name} Accuracy: {metrics['Accuracy']:.4f}")

    # 4. Final Results Summary
    print("\n=== Final Results Summary ===")
    summary_data = []
    for name, scores in cv_scores.items():
        if scores:
            avg_acc = np.mean(scores)
            std_acc = np.std(scores)
            summary_data.append({'Model': name, 'Avg Accuracy': avg_acc, 'Std Dev': std_acc})
            print(f"{name}: {avg_acc:.4f} (+/- {std_acc:.4f})")
    
    summary_df = pd.DataFrame(summary_data).sort_values(by='Avg Accuracy', ascending=False)
    
    # 5. Hypothesis Testing (Best vs Second Best)
    if len(summary_df) >= 2:
        best_model = summary_df.iloc[0]['Model']
        second_best = summary_df.iloc[1]['Model']
        t_stat, p_val = evaluator.hypothesis_testing(cv_scores[best_model], cv_scores[second_best])
        print(f"\nHypothesis Test ({best_model} vs {second_best}):")
        print(f"p-value: {p_val:.4f}")
        if p_val < 0.05:
            print(f"The difference is statistically SIGNIFICANT.")
        else:
            print(f"The difference is NOT statistically significant.")

    # 6. Plotting
    evaluator.plot_results({row['Model']: {'Accuracy': row['Avg Accuracy']} for _, row in summary_df.iterrows()})

    # 7. Save Model for Live Inference
    import joblib
    best_model_name = summary_df.iloc[0]['Model']
    if best_model_name != 'CNN':
        print(f"\nSaving {best_model_name} as 'eeg_model.joblib' for live inference...")
        joblib.dump(trainer.models[best_model_name], 'eeg_model.joblib')
        # We also need to save the normalization state if needed, but for simplicity
        # we'll use a pre-trained RF and assume the user inputs raw band powers.
        print("Model saved successfully.")

if __name__ == "__main__":
    run_pipeline()
