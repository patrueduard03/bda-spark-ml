"""
Spark-based Distributed Processing
Handles distributed computation of EO indices using PySpark.
"""

import os
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
import pandas as pd


def create_spark_session(app_name: str = "BDA-EO-Pipeline", 
                         driver_memory: str = "2g",
                         executor_memory: str = "2g") -> SparkSession:
    """
    Create and configure a SparkSession optimized for local execution.
    
    Args:
        app_name: Name of the Spark application
        driver_memory: Memory allocation for the driver
        executor_memory: Memory allocation for executors
    
    Returns:
        Configured SparkSession
    """
    # Get memory settings from environment or use defaults
    driver_mem = os.environ.get("SPARK_DRIVER_MEMORY", driver_memory)
    executor_mem = os.environ.get("SPARK_EXECUTOR_MEMORY", executor_memory)
    
    spark = SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.driver.memory", driver_mem) \
        .config("spark.executor.memory", executor_mem) \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .config("spark.driver.extraJavaOptions", "-Xss4M") \
        .config("spark.executor.extraJavaOptions", "-Xss4M") \
        .getOrCreate()
    
    # Set log level to reduce verbosity
    spark.sparkContext.setLogLevel("WARN")
    
    print(f"✓ Spark session created: {app_name}")
    print(f"  Driver memory: {driver_mem}, Executor memory: {executor_mem}")
    print(f"  Spark version: {spark.version}")
    
    return spark


def pandas_to_spark(spark: SparkSession, pdf: pd.DataFrame) -> DataFrame:
    """
    Convert a pandas DataFrame to a Spark DataFrame.
    
    Args:
        spark: Active SparkSession
        pdf: Pandas DataFrame to convert
    
    Returns:
        Spark DataFrame
    """
    sdf = spark.createDataFrame(pdf)
    print(f"✓ Converted pandas DataFrame to Spark ({sdf.count()} rows, {len(sdf.columns)} columns)")
    return sdf


def spark_to_pandas(sdf: DataFrame) -> pd.DataFrame:
    """
    Convert a Spark DataFrame to a pandas DataFrame.
    
    Args:
        sdf: Spark DataFrame to convert
    
    Returns:
        Pandas DataFrame
    """
    pdf = sdf.toPandas()
    print(f"✓ Converted Spark DataFrame to pandas ({len(pdf)} rows)")
    return pdf


def compute_eo_indices_spark(sdf: DataFrame) -> DataFrame:
    """
    Compute EO indices using Spark SQL operations.
    
    This function performs distributed computation of NDWI, NDMI, and EVI
    across the Spark cluster.
    
    Args:
        sdf: Spark DataFrame with spectral band columns
    
    Returns:
        Spark DataFrame with additional index columns
    """
    # NDWI = (Green - NIR) / (Green + NIR)
    sdf = sdf.withColumn(
        "NDWI",
        F.when(
            (F.col("Green") + F.col("NIR")) != 0,
            (F.col("Green") - F.col("NIR")) / (F.col("Green") + F.col("NIR"))
        ).otherwise(0.0).cast(DoubleType())
    )
    
    # NDMI = (NIR - SWIR1) / (NIR + SWIR1)
    sdf = sdf.withColumn(
        "NDMI",
        F.when(
            (F.col("NIR") + F.col("SWIR1")) != 0,
            (F.col("NIR") - F.col("SWIR1")) / (F.col("NIR") + F.col("SWIR1"))
        ).otherwise(0.0).cast(DoubleType())
    )
    
    # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    sdf = sdf.withColumn(
        "EVI",
        F.when(
            (F.col("NIR") + 6*F.col("Red") - 7.5*F.col("Blue") + 1) != 0,
            2.5 * (F.col("NIR") - F.col("Red")) / 
            (F.col("NIR") + 6*F.col("Red") - 7.5*F.col("Blue") + 1)
        ).otherwise(0.0).cast(DoubleType())
    )
    
    # Clip EVI to [-1, 1] range
    sdf = sdf.withColumn(
        "EVI",
        F.greatest(F.lit(-1.0), F.least(F.lit(1.0), F.col("EVI")))
    )
    
    print("✓ Computed EO indices using Spark")
    return sdf


def show_spark_statistics(sdf: DataFrame, index_columns: list = ["NDWI", "NDMI", "EVI"]):
    """
    Display statistics for the computed indices.
    
    Args:
        sdf: Spark DataFrame with index columns
        index_columns: List of index column names to analyze
    """
    print("\n--- EO Index Statistics (Spark) ---")
    for col_name in index_columns:
        stats = sdf.select(
            F.min(col_name).alias("min"),
            F.max(col_name).alias("max"),
            F.mean(col_name).alias("mean"),
            F.stddev(col_name).alias("std")
        ).collect()[0]
        print(f"  {col_name}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
              f"mean={stats['mean']:.4f}, std={stats['std']:.4f}")


def process_with_spark(features: pd.DataFrame, labels: pd.Series = None) -> pd.DataFrame:
    """
    Main function to process data using Spark.
    
    Args:
        features: Pandas DataFrame with spectral bands
        labels: Optional pandas Series with labels
    
    Returns:
        Pandas DataFrame with computed indices
    """
    # Create Spark session
    spark = create_spark_session()
    
    try:
        # Add labels if provided
        if labels is not None:
            features = features.copy()
            features["LandCover"] = labels
        
        # Convert to Spark
        sdf = pandas_to_spark(spark, features)
        
        # Compute indices
        sdf_with_indices = compute_eo_indices_spark(sdf)
        
        # Show statistics
        show_spark_statistics(sdf_with_indices)
        
        # Convert back to pandas
        result = spark_to_pandas(sdf_with_indices)
        
        return result
        
    finally:
        # Stop Spark session
        spark.stop()
        print("✓ Spark session stopped")


if __name__ == "__main__":
    # Test Spark processing
    from data_generator import generate_synthetic_dataset
    
    features, labels = generate_synthetic_dataset(n_samples=5000)
    result = process_with_spark(features, labels)
    
    print("\nSample processed data:")
    print(result.head())
