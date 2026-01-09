"""
ML Classifiers Module
Provides classifier configurations and utilities for the pipeline.
"""

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from typing import Dict, Any, List, Tuple


def get_classifiers() -> Dict[str, Any]:
    """
    Get a dictionary of classifier instances with default parameters.
    
    Returns:
        Dictionary mapping classifier names to instances
    """
    classifiers = {
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
        "SVM": SVC(random_state=42, probability=True)
    }
    return classifiers


def get_hyperparameter_grids() -> Dict[str, Dict[str, List]]:
    """
    Get hyperparameter search grids for each classifier.
    
    The grids are kept reasonably small to ensure quick execution
    while still demonstrating hyperparameter optimization.
    
    Returns:
        Dictionary mapping classifier names to parameter grids
    """
    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        },
        "GradientBoosting": {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 5, 7],
            "min_samples_split": [2, 5]
        },
        "LogisticRegression": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs", "saga"]
        },
        "SVM": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf", "poly"],
            "gamma": ["scale", "auto"]
        }
    }
    return param_grids


def get_reduced_hyperparameter_grids() -> Dict[str, Dict[str, List]]:
    """
    Get reduced hyperparameter grids for faster execution.
    Useful for testing or resource-constrained environments.
    
    Returns:
        Dictionary mapping classifier names to reduced parameter grids
    """
    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100],
            "max_depth": [10, 20],
            "min_samples_split": [2, 5]
        },
        "GradientBoosting": {
            "n_estimators": [50, 100],
            "learning_rate": [0.1, 0.2],
            "max_depth": [3, 5]
        },
        "LogisticRegression": {
            "C": [0.1, 1.0, 10.0],
            "penalty": ["l2"]
        },
        "SVM": {
            "C": [1.0, 10.0],
            "kernel": ["rbf"],
            "gamma": ["scale"]
        }
    }
    return param_grids


def create_classifier_with_params(classifier_name: str, params: Dict[str, Any]) -> Any:
    """
    Create a classifier instance with specified parameters.
    
    Args:
        classifier_name: Name of the classifier
        params: Dictionary of parameters to set
    
    Returns:
        Configured classifier instance
    """
    base_classifiers = {
        "RandomForest": RandomForestClassifier,
        "GradientBoosting": GradientBoostingClassifier,
        "LogisticRegression": LogisticRegression,
        "SVM": SVC
    }
    
    if classifier_name not in base_classifiers:
        raise ValueError(f"Unknown classifier: {classifier_name}")
    
    # Add common parameters
    full_params = params.copy()
    full_params["random_state"] = 42
    
    if classifier_name == "SVM":
        full_params["probability"] = True
    elif classifier_name == "LogisticRegression":
        full_params["max_iter"] = 1000
        full_params["n_jobs"] = -1
    elif classifier_name == "RandomForest":
        full_params["n_jobs"] = -1
    
    return base_classifiers[classifier_name](**full_params)


if __name__ == "__main__":
    # Test classifier configurations
    classifiers = get_classifiers()
    grids = get_hyperparameter_grids()
    
    print("Available classifiers:")
    for name, clf in classifiers.items():
        print(f"  - {name}: {type(clf).__name__}")
    
    print("\nHyperparameter grid sizes:")
    for name, grid in grids.items():
        total_combinations = 1
        for param, values in grid.items():
            total_combinations *= len(values)
        print(f"  - {name}: {total_combinations} combinations")
