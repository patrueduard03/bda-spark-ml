"""
Dask-based Hyperparameter Optimization
Performs parallel hyperparameter search using Dask distributed computing.
"""

import os
import time
import numpy as np
from typing import Dict, Any, List, Tuple
from itertools import product

from dask.distributed import Client, LocalCluster
from dask import delayed, compute
from sklearn.model_selection import cross_val_score
from tqdm import tqdm

from src.classifiers import get_hyperparameter_grids, get_reduced_hyperparameter_grids, create_classifier_with_params


def create_dask_client(n_workers: int = None) -> Client:
    """
    Create a Dask distributed client with a local cluster.
    
    Args:
        n_workers: Number of workers (default: number of CPU cores / 2)
    
    Returns:
        Dask Client instance
    """
    if n_workers is None:
        n_workers = int(os.environ.get("DASK_WORKERS", max(1, os.cpu_count() // 2)))
    
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=2,
        memory_limit="1GB"
    )
    client = Client(cluster)
    
    print(f"✓ Dask client created with {n_workers} workers")
    print(f"  Dashboard: {client.dashboard_link}")
    
    return client


def generate_param_combinations(param_grid: Dict[str, List]) -> List[Dict[str, Any]]:
    """
    Generate all combinations of parameters from a grid.
    
    Args:
        param_grid: Dictionary mapping parameter names to value lists
    
    Returns:
        List of parameter dictionaries
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    
    combinations = []
    for combo in product(*values):
        param_dict = dict(zip(keys, combo))
        combinations.append(param_dict)
    
    return combinations


@delayed
def evaluate_params(classifier_name: str, params: Dict[str, Any], 
                   X: np.ndarray, y: np.ndarray, cv: int = 3) -> Tuple[Dict[str, Any], float]:
    """
    Evaluate a parameter combination using cross-validation.
    This function is decorated with @delayed for Dask parallel execution.
    
    Args:
        classifier_name: Name of the classifier
        params: Parameter dictionary
        X: Feature matrix
        y: Target vector
        cv: Number of cross-validation folds
    
    Returns:
        Tuple of (parameters, mean CV score)
    """
    try:
        clf = create_classifier_with_params(classifier_name, params)
        scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy', n_jobs=1)
        mean_score = np.mean(scores)
        return (params, mean_score)
    except Exception as e:
        print(f"Error with params {params}: {e}")
        return (params, 0.0)


def optimize_classifier(classifier_name: str, X: np.ndarray, y: np.ndarray,
                        param_grid: Dict[str, List] = None, 
                        cv: int = 3,
                        use_reduced: bool = True) -> Tuple[Dict[str, Any], float]:
    """
    Perform hyperparameter optimization for a single classifier using Dask.
    
    Args:
        classifier_name: Name of the classifier
        X: Feature matrix
        y: Target vector
        param_grid: Parameter grid (uses default if None)
        cv: Number of cross-validation folds
        use_reduced: Whether to use reduced parameter grid
    
    Returns:
        Tuple of (best parameters, best score)
    """
    if param_grid is None:
        if use_reduced:
            all_grids = get_reduced_hyperparameter_grids()
        else:
            all_grids = get_hyperparameter_grids()
        param_grid = all_grids.get(classifier_name, {})
    
    param_combinations = generate_param_combinations(param_grid)
    n_combinations = len(param_combinations)
    
    print(f"\n  Optimizing {classifier_name}: {n_combinations} parameter combinations")
    
    # Create delayed tasks
    tasks = [
        evaluate_params(classifier_name, params, X, y, cv)
        for params in param_combinations
    ]
    
    # Execute in parallel
    results = compute(*tasks)
    
    # Find best
    best_params, best_score = max(results, key=lambda x: x[1])
    
    print(f"  ✓ Best score: {best_score:.4f}")
    print(f"    Best params: {best_params}")
    
    return best_params, best_score


def optimize_all_classifiers(X: np.ndarray, y: np.ndarray,
                             classifier_names: List[str] = None,
                             cv: int = 3,
                             use_reduced: bool = True) -> Dict[str, Tuple[Dict[str, Any], float]]:
    """
    Perform hyperparameter optimization for all classifiers.
    
    Args:
        X: Feature matrix
        y: Target vector
        classifier_names: List of classifier names (default: all)
        cv: Number of cross-validation folds
        use_reduced: Whether to use reduced parameter grids
    
    Returns:
        Dictionary mapping classifier names to (best_params, best_score) tuples
    """
    if classifier_names is None:
        classifier_names = ["RandomForest", "GradientBoosting", "LogisticRegression", "SVM"]
    
    print("\n" + "="*60)
    print("DASK HYPERPARAMETER OPTIMIZATION")
    print("="*60)
    
    # Create Dask client
    client = create_dask_client()
    
    try:
        results = {}
        start_time = time.time()
        
        for clf_name in classifier_names:
            clf_start = time.time()
            best_params, best_score = optimize_classifier(
                clf_name, X, y, cv=cv, use_reduced=use_reduced
            )
            clf_time = time.time() - clf_start
            results[clf_name] = (best_params, best_score)
            print(f"  Time: {clf_time:.2f}s")
        
        total_time = time.time() - start_time
        print(f"\n✓ Total optimization time: {total_time:.2f}s")
        
        return results
        
    finally:
        client.close()
        print("✓ Dask client closed")


if __name__ == "__main__":
    # Test Dask optimization with synthetic data
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=1000, n_features=9, n_classes=4, 
                                n_informative=6, random_state=42)
    
    results = optimize_all_classifiers(X, y, use_reduced=True, cv=3)
    
    print("\n" + "="*60)
    print("OPTIMIZATION RESULTS")
    print("="*60)
    for name, (params, score) in results.items():
        print(f"{name}: {score:.4f}")
