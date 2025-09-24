"""
Model training and evaluation module for ML comparison project.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve
)
from sklearn.model_selection import cross_val_score
import time
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Handles training and evaluation of multiple ML models.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.training_times = {}
        
    def initialize_models(self):
        """
        Initialize the ML models to be compared.
        """
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            ),
            'SVM': SVC(
                random_state=self.random_state,
                probability=True
            ),
            'Random Forest': RandomForestClassifier(
                random_state=self.random_state,
                n_estimators=100
            )
        }
        
    def train_models(self, X_train, y_train):
        """
        Train all models on the training data.
        
        Args:
            X_train (array): Training features
            y_train (array): Training targets
        """
        if not self.models:
            self.initialize_models()
            
        print("Training models...")
        for name, model in self.models.items():
            print(f"  Training {name}...")
            start_time = time.time()
            model.fit(X_train, y_train)
            end_time = time.time()
            self.training_times[name] = end_time - start_time
            print(f"  {name} trained in {self.training_times[name]:.2f} seconds")
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models on test data.
        
        Args:
            X_test (array): Test features
            y_test (array): Test targets
        """
        print("\nEvaluating models...")
        
        for name, model in self.models.items():
            print(f"  Evaluating {name}...")
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1_score': f1_score(y_test, y_pred, average='weighted')
            }
            
            # Add AUC if binary classification
            if len(np.unique(y_test)) == 2 and y_pred_proba is not None:
                metrics['auc'] = roc_auc_score(y_test, y_pred_proba)
            
            # Store results
            self.results[name] = {
                'metrics': metrics,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'classification_report': classification_report(y_test, y_pred),
                'training_time': self.training_times[name]
            }
    
    def cross_validate_models(self, X, y, cv=5):
        """
        Perform cross-validation for all models.
        
        Args:
            X (array): Features
            y (array): Target
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation results
        """
        if not self.models:
            self.initialize_models()
            
        cv_results = {}
        
        print(f"\nPerforming {cv}-fold cross-validation...")
        for name, model in self.models.items():
            print(f"  Cross-validating {name}...")
            
            # Perform cross-validation for multiple metrics
            cv_scores = {
                'accuracy': cross_val_score(model, X, y, cv=cv, scoring='accuracy'),
                'precision': cross_val_score(model, X, y, cv=cv, scoring='precision_weighted'),
                'recall': cross_val_score(model, X, y, cv=cv, scoring='recall_weighted'),
                'f1': cross_val_score(model, X, y, cv=cv, scoring='f1_weighted')
            }
            
            # Calculate mean and std for each metric
            cv_summary = {}
            for metric, scores in cv_scores.items():
                cv_summary[metric] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores
                }
            
            cv_results[name] = cv_summary
            
        return cv_results
    
    def get_results_summary(self):
        """
        Get a summary of all model results.
        
        Returns:
            DataFrame: Summary of model performance
        """
        if not self.results:
            return None
            
        summary_data = []
        for name, result in self.results.items():
            metrics = result['metrics']
            row = {
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'Training Time (s)': result['training_time']
            }
            
            if 'auc' in metrics:
                row['AUC'] = metrics['auc']
                
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.round(4)
        
        return summary_df
    
    def get_best_model(self, metric='f1_score'):
        """
        Get the best performing model based on a specific metric.
        
        Args:
            metric (str): Metric to use for comparison
            
        Returns:
            tuple: (model_name, model_object, best_score)
        """
        if not self.results:
            return None
            
        best_score = -1
        best_model_name = None
        
        for name, result in self.results.items():
            score = result['metrics'][metric]
            if score > best_score:
                best_score = score
                best_model_name = name
        
        best_model = self.models[best_model_name]
        
        return best_model_name, best_model, best_score