"""
Synthetic Satellite Data Generator
Generates synthetic Sentinel-2-like spectral band data for land cover classification.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


# Land cover class definitions with typical spectral signatures
LAND_COVER_CLASSES = {
    0: "Water",
    1: "Vegetation", 
    2: "Urban",
    3: "Bare_Soil"
}

# Spectral signatures (approximate reflectance values for each band)
# Bands: Blue, Green, Red, NIR, SWIR1, SWIR2
SPECTRAL_SIGNATURES = {
    "Water": {
        "Blue": (0.05, 0.15),
        "Green": (0.03, 0.12),
        "Red": (0.02, 0.08),
        "NIR": (0.01, 0.05),
        "SWIR1": (0.01, 0.03),
        "SWIR2": (0.01, 0.02)
    },
    "Vegetation": {
        "Blue": (0.02, 0.06),
        "Green": (0.05, 0.12),
        "Red": (0.03, 0.08),
        "NIR": (0.30, 0.60),
        "SWIR1": (0.15, 0.30),
        "SWIR2": (0.08, 0.20)
    },
    "Urban": {
        "Blue": (0.08, 0.18),
        "Green": (0.10, 0.20),
        "Red": (0.12, 0.25),
        "NIR": (0.15, 0.30),
        "SWIR1": (0.20, 0.35),
        "SWIR2": (0.15, 0.30)
    },
    "Bare_Soil": {
        "Blue": (0.10, 0.20),
        "Green": (0.15, 0.28),
        "Red": (0.20, 0.35),
        "NIR": (0.25, 0.40),
        "SWIR1": (0.30, 0.45),
        "SWIR2": (0.25, 0.40)
    }
}


def generate_band_values(class_name: str, band: str, n_samples: int, noise_level: float = 0.02) -> np.ndarray:
    """
    Generate synthetic reflectance values for a specific band and land cover class.
    
    Args:
        class_name: Name of the land cover class
        band: Spectral band name
        n_samples: Number of samples to generate
        noise_level: Standard deviation of Gaussian noise to add
    
    Returns:
        Array of reflectance values
    """
    min_val, max_val = SPECTRAL_SIGNATURES[class_name][band]
    base_values = np.random.uniform(min_val, max_val, n_samples)
    noise = np.random.normal(0, noise_level, n_samples)
    values = np.clip(base_values + noise, 0, 1)
    return values


def generate_synthetic_dataset(
    n_samples: int = 10000,
    class_distribution: Optional[dict] = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate a synthetic satellite dataset with spectral bands and land cover labels.
    
    Args:
        n_samples: Total number of samples to generate
        class_distribution: Dict mapping class names to proportions (default: equal)
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (features DataFrame, labels Series)
    """
    np.random.seed(random_state)
    
    # Default: equal distribution
    if class_distribution is None:
        class_distribution = {name: 1.0/len(LAND_COVER_CLASSES) for name in SPECTRAL_SIGNATURES.keys()}
    
    bands = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
    all_data = []
    all_labels = []
    
    for class_id, class_name in LAND_COVER_CLASSES.items():
        n_class_samples = int(n_samples * class_distribution.get(class_name, 0.25))
        
        class_data = {}
        for band in bands:
            class_data[band] = generate_band_values(class_name, band, n_class_samples)
        
        class_df = pd.DataFrame(class_data)
        all_data.append(class_df)
        all_labels.extend([class_id] * n_class_samples)
    
    # Combine all classes
    features = pd.concat(all_data, ignore_index=True)
    labels = pd.Series(all_labels, name="LandCover")
    
    # Shuffle the dataset
    shuffle_idx = np.random.permutation(len(features))
    features = features.iloc[shuffle_idx].reset_index(drop=True)
    labels = labels.iloc[shuffle_idx].reset_index(drop=True)
    
    print(f"✓ Generated synthetic dataset with {len(features)} samples")
    print(f"  Classes: {dict(labels.value_counts().sort_index())}")
    
    return features, labels


def save_dataset(features: pd.DataFrame, labels: pd.Series, output_path: str = "data/synthetic_satellite_data.csv"):
    """Save the generated dataset to CSV."""
    df = features.copy()
    df["LandCover"] = labels
    df.to_csv(output_path, index=False)
    print(f"✓ Dataset saved to {output_path}")


if __name__ == "__main__":
    # Test data generation
    features, labels = generate_synthetic_dataset(n_samples=1000)
    print("\nSample data:")
    print(features.head())
    print(f"\nLabel distribution:\n{labels.value_counts()}")
