# Big Data ML Pipeline

A distributed machine learning pipeline for Earth Observation (EO) indices computation and land cover classification.

**Authors:** Gheorghe Eduard Patru & Cristian Mihoc  
**Course:** Big Data Applications - Master's Degree  
**University:** West University of Timișoara

---

## Project Overview

This project demonstrates a complete big data machine learning pipeline that:

1. Generates synthetic satellite data simulating Sentinel-2 spectral bands
2. Computes EO indices (NDWI, NDMI, EVI) using Apache Spark for distributed processing
3. Optimizes hyperparameters across multiple classifiers using Dask for parallel computing
4. Evaluates models with comprehensive metrics and visualizations

### EO Indices Computed

| Index | Formula | Purpose |
|-------|---------|---------|
| NDWI | (Green - NIR) / (Green + NIR) | Water body detection |
| NDMI | (NIR - SWIR1) / (NIR + SWIR1) | Moisture content estimation |
| EVI | 2.5 × (NIR - Red) / (NIR + 6×Red - 7.5×Blue + 1) | Enhanced vegetation monitoring |

### Classifiers

- Random Forest
- Gradient Boosting
- Logistic Regression
- Support Vector Machine (SVM)

---

## Quick Start with Docker

### Prerequisites

- Docker Desktop installed
- At least 4GB RAM available

### Run the Pipeline

```bash
# Clone the repository
git clone <repository-url>
cd bda-spark-ml

# Build and run with Docker Compose
docker-compose up --build

# Or use the run script with custom sample size
./run.sh 10000
```

### Check Results

After the pipeline completes, check the `outputs/` directory for:

- `results.csv` - Performance metrics for all models
- `results.json` - Detailed results in JSON format
- `confusion_matrices.png` - Confusion matrices visualization
- `metrics_comparison.png` - Bar chart comparing model performance

---

## Local Development (Without Docker)

### Prerequisites

- Python 3.11+
- Java 17+ (required for Spark)

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python main.py
```

### CLI Options

```bash
python main.py --help

Options:
  -n, --n-samples    Number of synthetic samples (default: 10000)
  -t, --test-size    Test set proportion (default: 0.2)
  --full-grid        Use full hyperparameter grid (slower)
  -cv, --cv-folds    Cross-validation folds (default: 3)
  -o, --output-dir   Output directory (default: outputs)
```

### Examples

```bash
# Quick test with fewer samples
python main.py -n 1000

# Full hyperparameter search
python main.py -n 20000 --full-grid

# Custom output directory
python main.py -o my_results
```

---

## Project Structure

```
bda-spark-ml/
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Docker Compose configuration
├── requirements.txt        # Python dependencies
├── main.py                 # Main pipeline orchestration
├── run.sh                  # Shell script to run pipeline
├── README.md               # This file
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py   # Synthetic satellite data generation
│   ├── eo_indices.py       # NDWI, NDMI, EVI calculations
│   ├── spark_processing.py # Spark distributed processing
│   ├── dask_optimizer.py   # Dask hyperparameter optimization
│   ├── classifiers.py      # ML classifier configurations
│   └── evaluation.py       # Metrics and reporting
│
├── data/                   # Generated data (created at runtime)
│   └── processed_data.csv
│
├── outputs/                # Results (created at runtime)
│   ├── results.csv
│   ├── results.json
│   ├── confusion_matrices.png
│   └── metrics_comparison.png
│
└── presentation/           # Beamer LaTeX presentation
    └── presentation.tex
```

---

## Architecture

```
+---------------------------+
|   Synthetic Data Generator |
|   (Sentinel-2 bands)       |
+-------------+-------------+
              |
              v
+---------------------------+
|   Apache Spark Processing  |
|   NDWI, NDMI, EVI indices  |
+-------------+-------------+
              |
              v
+---------------------------+
|   Dask Hyperparameter     |
|   Optimization (parallel)  |
+-------------+-------------+
              |
    +---------+---------+
    |         |         |
    v         v         v
+-------+ +-------+ +-------+
|  RF   | |  GB   | |  LR   |
+-------+ +-------+ +-------+
    |         |         |
    +---------+---------+
              |
              v
+---------------------------+
|   Evaluation & Reports     |
+---------------------------+
```

---

## Sample Output

### Performance Metrics

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Random Forest | 0.994 | 0.994 | 0.994 | 0.994 |
| SVM | 0.993 | 0.993 | 0.993 | 0.993 |
| Gradient Boosting | 0.992 | 0.992 | 0.992 | 0.992 |
| Logistic Regression | 0.992 | 0.992 | 0.992 | 0.992 |

Results may vary based on random seed and hyperparameters.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| SPARK_DRIVER_MEMORY | 2g | Spark driver memory |
| SPARK_EXECUTOR_MEMORY | 2g | Spark executor memory |
| DASK_WORKERS | 4 | Number of Dask workers |

### Docker Resource Limits

The Docker container is configured with:
- Memory limit: 4GB
- Memory reservation: 2GB

Adjust in `docker-compose.yml` if needed.

---

## References

- Apache Spark Documentation: https://spark.apache.org/docs/latest/
- Dask Documentation: https://docs.dask.org/
- Scikit-learn Documentation: https://scikit-learn.org/stable/
- Sentinel-2 Spectral Bands: https://sentinels.copernicus.eu/

---

## License

This project is developed for educational purposes as part of the Big Data Applications Master's course at West University of Timișoara.
