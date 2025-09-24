"""
Main execution script for ML model comparison project.

This script demonstrates the complete workflow:
1. Data loading and preprocessing
2. Model training (Logistic Regression, SVM, Random Forest)
3. Model evaluation with multiple metrics
4. Visualization of results
5. Cross-validation analysis
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer
from src.visualizer import ModelVisualizer


def main():
    """
    Main function to run the complete ML model comparison workflow.
    """
    print("=" * 60)
    print("ML MODEL COMPARISON PROJECT")
    print("=" * 60)
    print(f"Execution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Set random seed for reproducibility
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)
    
    # Initialize components
    data_processor = DataProcessor(random_state=RANDOM_STATE)
    model_trainer = ModelTrainer(random_state=RANDOM_STATE)
    visualizer = ModelVisualizer()
    
    # Create results directory if it doesn't exist
    results_dir = "results"
    viz_dir = "visualizations"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    print("Step 1: Loading and preprocessing data...")
    print("-" * 40)
    
    # Load or generate data
    X, y = data_processor.load_data()  # Uses generated sample data
    
    # Get data information
    data_info = data_processor.get_data_info(X, y)
    # Convert numpy types to native Python types for JSON serialization
    data_info['class_distribution'] = {str(k): int(v) for k, v in data_info['class_distribution'].items()}
    data_info['feature_stats']['mean'] = data_info['feature_stats']['mean'].tolist()
    data_info['feature_stats']['std'] = data_info['feature_stats']['std'].tolist()
    data_info['feature_stats']['min'] = data_info['feature_stats']['min'].tolist()
    data_info['feature_stats']['max'] = data_info['feature_stats']['max'].tolist()
    
    print(f"Dataset Info:")
    print(f"  - Samples: {data_info['n_samples']}")
    print(f"  - Features: {data_info['n_features']}")
    print(f"  - Classes: {data_info['n_classes']}")
    print(f"  - Class distribution: {data_info['class_distribution']}")
    print()
    
    # Preprocess data
    X_train, X_test, y_train, y_test = data_processor.preprocess_data(X, y)
    print(f"Train set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    print()
    
    print("Step 2: Training models...")
    print("-" * 40)
    
    # Train models
    model_trainer.train_models(X_train, y_train)
    print()
    
    print("Step 3: Evaluating models...")
    print("-" * 40)
    
    # Evaluate models
    model_trainer.evaluate_models(X_test, y_test)
    
    # Get results summary
    summary_df = model_trainer.get_results_summary()
    print("\nModel Performance Summary:")
    print(summary_df.to_string(index=False))
    print()
    
    # Find best model
    best_name, best_model, best_score = model_trainer.get_best_model('f1_score')
    print(f"Best model: {best_name} (F1-Score: {best_score:.4f})")
    print()
    
    print("Step 4: Cross-validation analysis...")
    print("-" * 40)
    
    # Perform cross-validation
    cv_results = model_trainer.cross_validate_models(X, y, cv=5)
    
    # Display CV results
    print("Cross-Validation Results (5-fold):")
    for model_name, results in cv_results.items():
        print(f"\n{model_name}:")
        for metric, stats in results.items():
            print(f"  {metric.capitalize()}: {stats['mean']:.4f} (+/- {stats['std']*2:.4f})")
    print()
    
    print("Step 5: Creating visualizations...")
    print("-" * 40)
    
    # Create comprehensive dashboard
    visualizer.create_model_comparison_dashboard(
        results=model_trainer.results,
        summary_df=summary_df,
        models=model_trainer.models,
        X_test=X_test,
        y_test=y_test,
        cv_results=cv_results,
        save_dir=viz_dir
    )
    
    print("Step 6: Saving results...")
    print("-" * 40)
    
    # Save results to files
    summary_df.to_csv(f"{results_dir}/model_comparison_summary.csv", index=False)
    print(f"Model summary saved to {results_dir}/model_comparison_summary.csv")
    
    # Save detailed results
    detailed_results = {}
    for model_name, result in model_trainer.results.items():
        detailed_results[model_name] = {
            'metrics': result['metrics'],
            'training_time': result['training_time'],
            'classification_report': result['classification_report']
        }
    
    # Save CV results
    cv_summary = {}
    for model_name, results in cv_results.items():
        cv_summary[model_name] = {
            metric: {'mean': stats['mean'], 'std': stats['std']} 
            for metric, stats in results.items()
        }
    
    # Create comprehensive report
    report = {
        'execution_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_info': data_info,
        'model_performance': detailed_results,
        'cross_validation': cv_summary,
        'best_model': {
            'name': best_name,
            'f1_score': best_score
        }
    }
    
    # Save report as JSON
    import json
    with open(f"{results_dir}/detailed_report.json", 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Detailed report saved to {results_dir}/detailed_report.json")
    
    print()
    print("=" * 60)
    print("MODEL COMPARISON COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Results saved in: {results_dir}/")
    print(f"Visualizations saved in: {viz_dir}/")
    print(f"Best performing model: {best_name}")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print(f"\nExecution completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")