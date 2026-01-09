#!/usr/bin/env python3
"""
Big Data ML Pipeline - Main Orchestration

A distributed machine learning pipeline that:
1. Generates synthetic satellite data
2. Computes EO indices (NDWI, NDMI, EVI) using Spark
3. Performs hyperparameter optimization using Dask
4. Trains and evaluates multiple classifiers
5. Generates comprehensive reports

Authors: Gheorghe Eduard Patru & Cristian Mihoc
Course: Big Data Applications - Master's Degree
"""

import os
import sys
import time
import argparse
import warnings
import numpy as np
from datetime import datetime

from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import generate_synthetic_dataset, LAND_COVER_CLASSES
from src.spark_processing import process_with_spark
from src.dask_optimizer import optimize_all_classifiers
from src.classifiers import create_classifier_with_params
from src.evaluation import (
    evaluate_model, plot_all_confusion_matrices,
    plot_metrics_comparison, generate_report
)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def print_header():
    """Print the pipeline header."""
    print("\n" + "="*70)
    print("  BIG DATA ML PIPELINE")
    print("  EO Indices + Spark Processing + Dask Hyperparameter Optimization")
    print("  Authors: Gheorghe Eduard Patru & Cristian Mihoc")
    print("="*70 + "\n")


def run_pipeline(n_samples: int = 10000, 
                 test_size: float = 0.2,
                 use_reduced_grid: bool = True,
                 cv_folds: int = 3,
                 output_dir: str = "outputs"):
    """
    Run the complete ML pipeline.
    
    Args:
        n_samples: Number of samples to generate
        test_size: Test set proportion
        use_reduced_grid: Use reduced hyperparameter grid for faster execution
        cv_folds: Number of cross-validation folds
        output_dir: Directory for output files
    """
    start_time = time.time()
    print_header()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    # ===== STEP 1: Data Generation =====
    print("\n" + "-"*50)
    print("STEP 1: Generating Synthetic Satellite Data")
    print("-"*50)
    
    features, labels = generate_synthetic_dataset(n_samples=n_samples)
    print(f"  Dataset shape: {features.shape}")
    print(f"  Labels: {dict(labels.value_counts())}")
    
    # ===== STEP 2: Spark Processing =====
    print("\n" + "-"*50)
    print("STEP 2: Computing EO Indices with Spark")
    print("-"*50)
    
    processed_data = process_with_spark(features, labels)
    
    # Save processed data
    processed_data.to_csv("data/processed_data.csv", index=False)
    print(f"✓ Processed data saved to data/processed_data.csv")
    
    # ===== STEP 3: Prepare Features for ML =====
    print("\n" + "-"*50)
    print("STEP 3: Preparing Features for Machine Learning")
    print("-"*50)
    
    # Feature columns (original bands + computed indices)
    feature_columns = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2", "NDWI", "NDMI", "EVI"]
    
    X = processed_data[feature_columns].values
    y = processed_data["LandCover"].values
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    print(f"  Features: {len(feature_columns)}")
    
    # ===== STEP 4: Hyperparameter Optimization with Dask =====
    print("\n" + "-"*50)
    print("STEP 4: Hyperparameter Optimization with Dask")
    print("-"*50)
    
    best_params = optimize_all_classifiers(
        X_train, y_train,
        cv=cv_folds,
        use_reduced=use_reduced_grid
    )
    
    # ===== STEP 5: Train Final Models =====
    print("\n" + "-"*50)
    print("STEP 5: Training Final Models with Best Parameters")
    print("-"*50)
    
    trained_models = {}
    for clf_name, (params, cv_score) in best_params.items():
        print(f"\n  Training {clf_name}...")
        clf = create_classifier_with_params(clf_name, params)
        clf.fit(X_train, y_train)
        trained_models[clf_name] = clf
        print(f"  ✓ {clf_name} trained (CV score: {cv_score:.4f})")
    
    # ===== STEP 6: Evaluation =====
    print("\n" + "-"*50)
    print("STEP 6: Model Evaluation")
    print("-"*50)
    
    evaluation_results = {}
    for clf_name, clf in trained_models.items():
        result = evaluate_model(clf, X_test, y_test, clf_name)
        evaluation_results[clf_name] = result
    
    # ===== STEP 7: Generate Reports and Visualizations =====
    print("\n" + "-"*50)
    print("STEP 7: Generating Reports and Visualizations")
    print("-"*50)
    
    class_names = list(LAND_COVER_CLASSES.values())
    
    # Confusion matrices
    plot_all_confusion_matrices(evaluation_results, class_names, output_dir)
    
    # Metrics comparison
    plot_metrics_comparison(evaluation_results, output_dir)
    
    # Generate report
    report_df = generate_report(evaluation_results, best_params, output_dir)
    
    # ===== Summary =====
    total_time = time.time() - start_time
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"\n  Total execution time: {total_time:.2f} seconds")
    print(f"  Samples processed: {n_samples}")
    print(f"  Models trained: {len(trained_models)}")
    print(f"\n  Output files saved to: {output_dir}/")
    print(f"    - results.csv")
    print(f"    - results.json")
    print(f"    - confusion_matrices.png")
    print(f"    - metrics_comparison.png")
    
    # Find best model
    best_model = max(evaluation_results.items(), 
                     key=lambda x: x[1]['metrics']['accuracy'])
    print(f"\n  🏆 Best Model: {best_model[0]} (Accuracy: {best_model[1]['metrics']['accuracy']:.4f})")
    
    print("\n" + "="*70 + "\n")
    
    return evaluation_results, best_params


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Big Data ML Pipeline - EO Indices + Spark + Dask',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '-n', '--n-samples',
        type=int,
        default=10000,
        help='Number of synthetic samples to generate'
    )
    parser.add_argument(
        '-t', '--test-size',
        type=float,
        default=0.2,
        help='Proportion of data for testing (0.0-1.0)'
    )
    parser.add_argument(
        '--full-grid',
        action='store_true',
        help='Use full hyperparameter grid (slower but more thorough)'
    )
    parser.add_argument(
        '-cv', '--cv-folds',
        type=int,
        default=3,
        help='Number of cross-validation folds'
    )
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default='outputs',
        help='Output directory for results'
    )
    
    args = parser.parse_args()
    
    run_pipeline(
        n_samples=args.n_samples,
        test_size=args.test_size,
        use_reduced_grid=not args.full_grid,
        cv_folds=args.cv_folds,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
