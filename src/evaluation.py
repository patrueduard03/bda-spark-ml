"""
Evaluation and Reporting Module
Provides comprehensive model evaluation metrics and visualization.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                    y_proba: np.ndarray = None,
                    class_labels: List[str] = None) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for ROC-AUC)
        class_labels: List of class label names
    
    Returns:
        Dictionary of metric names to values
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # ROC-AUC if probabilities are provided
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                # Binary classification
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                # Multi-class - one-vs-rest
                y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
                metrics["roc_auc"] = roc_auc_score(y_true_bin, y_proba, 
                                                   average='macro', multi_class='ovr')
        except Exception as e:
            print(f"Could not compute ROC-AUC: {e}")
            metrics["roc_auc"] = None
    
    return metrics


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str = "Model") -> Dict[str, Any]:
    """
    Evaluate a trained model and return comprehensive results.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
    
    Returns:
        Dictionary with predictions, probabilities, and metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    
    # Probabilities if available
    y_proba = None
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n--- {model_name} Evaluation ---")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    if metrics.get('roc_auc'):
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    
    return {
        "model_name": model_name,
        "predictions": y_pred,
        "probabilities": y_proba,
        "metrics": metrics,
        "confusion_matrix": cm
    }


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str],
                           title: str = "Confusion Matrix",
                           save_path: str = None):
    """
    Plot a confusion matrix.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        title: Plot title
        save_path: Path to save the figure
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()


def plot_all_confusion_matrices(results: Dict[str, Dict], class_names: List[str],
                                 output_dir: str = "outputs"):
    """
    Plot confusion matrices for all models in a grid.
    
    Args:
        results: Dictionary of model evaluation results
        class_names: List of class names
        output_dir: Output directory
    """
    n_models = len(results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (name, result) in enumerate(results.items()):
        if idx >= 4:
            break
        ax = axes[idx]
        sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(f"{name}\nAccuracy: {result['metrics']['accuracy']:.3f}")
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrices.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_metrics_comparison(results: Dict[str, Dict], output_dir: str = "outputs"):
    """
    Create a bar chart comparing metrics across models.
    
    Args:
        results: Dictionary of model evaluation results
        output_dir: Output directory
    """
    # Prepare data
    metrics_to_plot = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    
    model_names = list(results.keys())
    n_models = len(model_names)
    n_metrics = len(metrics_to_plot)
    
    x = np.arange(n_metrics)
    width = 0.8 / n_models
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_models))
    
    for i, (name, result) in enumerate(results.items()):
        values = [result['metrics'][m] for m in metrics_to_plot]
        offset = (i - n_models/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colors[i])
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def generate_report(results: Dict[str, Dict], best_params: Dict[str, Dict],
                     output_dir: str = "outputs"):
    """
    Generate a comprehensive evaluation report.
    
    Args:
        results: Dictionary of model evaluation results
        best_params: Dictionary of best hyperparameters per model
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # CSV report
    report_data = []
    for name, result in results.items():
        row = {"Model": name}
        row.update(result['metrics'])
        if name in best_params:
            row["best_params"] = str(best_params[name][0])
        report_data.append(row)
    
    df = pd.DataFrame(report_data)
    csv_path = os.path.join(output_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved: {csv_path}")
    
    # JSON report
    json_report = {
        "models": {}
    }
    for name, result in results.items():
        metrics_clean = {k: float(v) if v is not None else None 
                        for k, v in result['metrics'].items()}
        json_report["models"][name] = {
            "metrics": metrics_clean,
            "best_params": best_params.get(name, (None, None))[0]
        }
    
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, 'w') as f:
        json.dump(json_report, f, indent=2)
    print(f"✓ Saved: {json_path}")
    
    # Print summary to console
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(df.to_string(index=False))
    
    return df


if __name__ == "__main__":
    # Test with dummy data
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    
    X, y = make_classification(n_samples=1000, n_features=9, n_classes=4,
                                n_informative=6, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    
    result = evaluate_model(clf, X_test, y_test, "RandomForest")
    
    class_names = ["Water", "Vegetation", "Urban", "Bare_Soil"]
    plot_confusion_matrix(result['confusion_matrix'], class_names, 
                          save_path="outputs/test_cm.png")
