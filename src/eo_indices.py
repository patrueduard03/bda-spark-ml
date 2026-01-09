"""
Earth Observation (EO) Indices Calculator
Computes NDWI, NDMI, and EVI indices from spectral band data.
"""

import numpy as np
import pandas as pd
from typing import Union


def safe_divide(numerator: np.ndarray, denominator: np.ndarray, fill_value: float = 0.0) -> np.ndarray:
    """
    Perform safe division, returning fill_value where denominator is zero.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.where(denominator != 0, numerator / denominator, fill_value)
    return result


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Compute Normalized Difference Water Index (NDWI).
    
    NDWI = (Green - NIR) / (Green + NIR)
    
    Purpose: Water body detection and delineation.
    Values range from -1 to 1, where higher values indicate water.
    
    Args:
        green: Green band reflectance values
        nir: Near-Infrared band reflectance values
    
    Returns:
        NDWI values
    """
    numerator = green - nir
    denominator = green + nir
    return safe_divide(numerator, denominator)


def compute_ndmi(nir: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """
    Compute Normalized Difference Moisture Index (NDMI).
    
    NDMI = (NIR - SWIR1) / (NIR + SWIR1)
    
    Purpose: Vegetation moisture content estimation.
    Values range from -1 to 1, where higher values indicate higher moisture.
    
    Args:
        nir: Near-Infrared band reflectance values
        swir1: Short-Wave Infrared 1 band reflectance values
    
    Returns:
        NDMI values
    """
    numerator = nir - swir1
    denominator = nir + swir1
    return safe_divide(numerator, denominator)


def compute_evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray,
                g: float = 2.5, c1: float = 6.0, c2: float = 7.5, l: float = 1.0) -> np.ndarray:
    """
    Compute Enhanced Vegetation Index (EVI).
    
    EVI = G × (NIR - Red) / (NIR + C1×Red - C2×Blue + L)
    
    Purpose: Enhanced vegetation monitoring with reduced atmospheric influence.
    Values typically range from -1 to 1, with vegetation showing positive values.
    
    Args:
        blue: Blue band reflectance values
        red: Red band reflectance values
        nir: Near-Infrared band reflectance values
        g: Gain factor (default 2.5)
        c1: Coefficient for red band aerosol resistance (default 6.0)
        c2: Coefficient for blue band aerosol resistance (default 7.5)
        l: Canopy background adjustment (default 1.0)
    
    Returns:
        EVI values
    """
    numerator = g * (nir - red)
    denominator = nir + c1 * red - c2 * blue + l
    evi = safe_divide(numerator, denominator)
    # Clip EVI to reasonable range
    return np.clip(evi, -1, 1)


def compute_all_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all EO indices from a DataFrame with spectral bands.
    
    Expected columns: Blue, Green, Red, NIR, SWIR1, SWIR2
    
    Args:
        df: DataFrame with spectral band columns
    
    Returns:
        DataFrame with original bands plus NDWI, NDMI, EVI columns
    """
    result = df.copy()
    
    # Compute indices
    result["NDWI"] = compute_ndwi(df["Green"].values, df["NIR"].values)
    result["NDMI"] = compute_ndmi(df["NIR"].values, df["SWIR1"].values)
    result["EVI"] = compute_evi(df["Blue"].values, df["Red"].values, df["NIR"].values)
    
    print(f"✓ Computed EO indices for {len(df)} samples")
    print(f"  NDWI range: [{result['NDWI'].min():.3f}, {result['NDWI'].max():.3f}]")
    print(f"  NDMI range: [{result['NDMI'].min():.3f}, {result['NDMI'].max():.3f}]")
    print(f"  EVI range: [{result['EVI'].min():.3f}, {result['EVI'].max():.3f}]")
    
    return result


if __name__ == "__main__":
    # Test with sample data
    from data_generator import generate_synthetic_dataset
    
    features, labels = generate_synthetic_dataset(n_samples=1000)
    features_with_indices = compute_all_indices(features)
    
    print("\nSample data with indices:")
    print(features_with_indices.head())
