"""
Visualization utilities for ML model comparison.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ModelVisualizer:
    """
    Creates visualizations for model comparison and evaluation.
    """
    
    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
    def plot_confusion_matrices(self, results, save_path=None):
        """
        Plot confusion matrices for all models.
        
        Args:
            results (dict): Model results containing confusion matrices
            save_path (str, optional): Path to save the plot
        """
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, result) in enumerate(results.items()):
            cm = result['confusion_matrix']
            
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                ax=axes[idx], cbar=True
            )
            
            axes[idx].set_title(f'{model_name}\nConfusion Matrix')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            # Save as JPEG with high quality
            plt.savefig(save_path.replace('.png', '.jpg'), dpi=300, bbox_inches='tight', format='jpeg')
            print(f"Confusion matrices saved to {save_path.replace('.png', '.jpg')}")
        
        plt.close()  # Close instead of showing
    
    def plot_metrics_comparison(self, summary_df, save_path=None):
        """
        Plot comparison of metrics across models.
        
        Args:
            summary_df (DataFrame): Summary of model performance
            save_path (str, optional): Path to save the plot
        """
        # Prepare data for plotting
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        if 'AUC' in summary_df.columns:
            metrics_to_plot.append('AUC')
        
        # Create subplot for each metric
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Bar plot for each metric
        for idx, metric in enumerate(metrics_to_plot):
            ax = axes[idx]
            bars = ax.bar(summary_df['Model'], summary_df[metric], 
                         color=self.colors[:len(summary_df)])
            
            ax.set_title(f'{metric} Comparison')
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom')
        
        # Training time comparison
        if len(metrics_to_plot) < 6:
            ax = axes[len(metrics_to_plot)]
            bars = ax.bar(summary_df['Model'], summary_df['Training Time (s)'], 
                         color=self.colors[:len(summary_df)])
            
            ax.set_title('Training Time Comparison')
            ax.set_ylabel('Time (seconds)')
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}s', ha='center', va='bottom')
        
        # Hide unused subplots
        for idx in range(len(metrics_to_plot) + 1, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path.replace('.png', '.jpg'), dpi=300, bbox_inches='tight', format='jpeg')
            print(f"Metrics comparison saved to {save_path.replace('.png', '.jpg')}")
            
        plt.close()  # Close instead of showing
    
    def plot_roc_curves(self, models, X_test, y_test, save_path=None):
        """
        Plot ROC curves for all models (binary classification only).
        
        Args:
            models (dict): Trained models
            X_test (array): Test features
            y_test (array): Test targets
            save_path (str, optional): Path to save the plot
        """
        if len(np.unique(y_test)) != 2:
            print("ROC curves are only available for binary classification.")
            return
        
        plt.figure(figsize=self.figsize)
        
        for idx, (name, model) in enumerate(models.items()):
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                y_pred_proba = model.decision_function(X_test)
            else:
                continue
                
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color=self.colors[idx], 
                    label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path.replace('.png', '.jpg'), dpi=300, bbox_inches='tight', format='jpeg')
            print(f"ROC curves saved to {save_path.replace('.png', '.jpg')}")
            
        plt.close()  # Close instead of showing
    
    def plot_cross_validation_results(self, cv_results, save_path=None):
        """
        Plot cross-validation results for all models.
        
        Args:
            cv_results (dict): Cross-validation results
            save_path (str, optional): Path to save the plot
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            
            # Prepare data for box plot
            data_for_plot = []
            labels = []
            
            for model_name, results in cv_results.items():
                data_for_plot.append(results[metric]['scores'])
                labels.append(model_name)
            
            # Create box plot
            bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)
            
            # Color the boxes
            for patch, color in zip(bp['boxes'], self.colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(f'Cross-Validation {metric.capitalize()} Scores')
            ax.set_ylabel(metric.capitalize())
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path.replace('.png', '.jpg'), dpi=300, bbox_inches='tight', format='jpeg')
            print(f"Cross-validation results saved to {save_path.replace('.png', '.jpg')}")
            
        plt.close()  # Close instead of showing
    
    def plot_feature_importance(self, model, feature_names=None, top_n=20, save_path=None):
        """
        Plot feature importance for tree-based models.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names (list, optional): Names of features
            top_n (int): Number of top features to show
            save_path (str, optional): Path to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            print("Feature importance is not available for this model.")
            return
        
        importances = model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importances))]
        
        # Sort features by importance
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=self.figsize)
        plt.title(f'Top {top_n} Feature Importances')
        plt.bar(range(len(indices)), importances[indices], color=self.colors[0])
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path.replace('.png', '.jpg'), dpi=300, bbox_inches='tight', format='jpeg')
            print(f"Feature importance plot saved to {save_path.replace('.png', '.jpg')}")
            
        plt.close()  # Close instead of showing
    
    def create_model_comparison_dashboard(self, results, summary_df, models, 
                                        X_test, y_test, cv_results=None, save_dir=None):
        """
        Create a comprehensive dashboard with all visualizations.
        
        Args:
            results (dict): Model results
            summary_df (DataFrame): Summary of model performance
            models (dict): Trained models
            X_test (array): Test features
            y_test (array): Test targets
            cv_results (dict, optional): Cross-validation results
            save_dir (str, optional): Directory to save plots
        """
        print("Creating model comparison dashboard...")
        
        # 1. Confusion Matrices
        save_path = f"{save_dir}/confusion_matrices.jpg" if save_dir else None
        self.plot_confusion_matrices(results, save_path)
        
        # 2. Metrics Comparison
        save_path = f"{save_dir}/metrics_comparison.jpg" if save_dir else None
        self.plot_metrics_comparison(summary_df, save_path)
        
        # 3. ROC Curves (if binary classification)
        if len(np.unique(y_test)) == 2:
            save_path = f"{save_dir}/roc_curves.jpg" if save_dir else None
            self.plot_roc_curves(models, X_test, y_test, save_path)
        
        # 4. Cross-validation results (if available)
        if cv_results:
            save_path = f"{save_dir}/cv_results.jpg" if save_dir else None
            self.plot_cross_validation_results(cv_results, save_path)
        
        # 5. Feature importance (for Random Forest)
        if 'Random Forest' in models:
            save_path = f"{save_dir}/feature_importance.jpg" if save_dir else None
            self.plot_feature_importance(models['Random Forest'], save_path=save_path)
        
        print("Dashboard creation completed!")