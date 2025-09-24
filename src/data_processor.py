"""
Data preprocessing utilities for ML model comparison.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Handles data loading, preprocessing, and splitting for ML experiments.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def generate_sample_data(self, n_samples=1000, n_features=20, n_classes=2):
        """
        Generate a sample classification dataset for demonstration.
        
        Args:
            n_samples (int): Number of samples to generate
            n_features (int): Number of features
            n_classes (int): Number of classes
            
        Returns:
            tuple: (X, y) features and target
        """
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=int(n_features * 0.7),
            n_redundant=int(n_features * 0.1),
            n_classes=n_classes,
            random_state=self.random_state,
            class_sep=0.8
        )
        return X, y
    
    def load_data(self, file_path=None):
        """
        Load data from file or generate sample data.
        
        Args:
            file_path (str, optional): Path to data file
            
        Returns:
            tuple: (X, y) features and target
        """
        if file_path:
            # Load from file (CSV expected)
            data = pd.read_csv(file_path)
            X = data.iloc[:, :-1].values
            y = data.iloc[:, -1].values
        else:
            # Generate sample data
            X, y = self.generate_sample_data()
            
        return X, y
    
    def preprocess_data(self, X, y, test_size=0.2):
        """
        Preprocess the data: split, scale, and encode if necessary.
        
        Args:
            X (array): Features
            y (array): Target
            test_size (float): Proportion of data for testing
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_data_info(self, X, y):
        """
        Get basic information about the dataset.
        
        Args:
            X (array): Features
            y (array): Target
            
        Returns:
            dict: Dataset information
        """
        unique_classes, class_counts = np.unique(y, return_counts=True)
        
        info = {
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'n_classes': len(unique_classes),
            'class_distribution': dict(zip(unique_classes, class_counts)),
            'feature_stats': {
                'mean': np.mean(X, axis=0),
                'std': np.std(X, axis=0),
                'min': np.min(X, axis=0),
                'max': np.max(X, axis=0)
            }
        }
        
        return info