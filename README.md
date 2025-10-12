## MLFlow MLOps Starter

A minimal repository to start tracking an image classification experiment (cats vs dogs) with MLflow.

### Project layout
- `main.py`: simple hello world script
- `model.py`: main model training script with MLflow integration (actual entry point)
- `model.ipynb`: exploratory notebook for prototyping
- `data_analysis.ipynb`: data analysis and exploration notebook
- `training_set/`: training images organized by class (cats/ and dogs/)
- `test_set/`: test images organized by class (cats/ and dogs/)
- `mlruns/`: MLflow tracking runs and model artifacts
- `MLproject`: MLflow project configuration for reproducible runs
- `Dockerfile`: container configuration for deployment
- `pyproject.toml`: project metadata and dependencies
- `uv.lock`: locked dependency versions

### Prerequisites
- Python 3.12+ recommended
- `uv` for dependency management (uses `pyproject.toml` / `uv.lock`)
- Docker (optional, for containerized runs)

### Dependencies
The project includes the following key dependencies:
- **MLflow** (>=3.4.0): Experiment tracking and model management
- **TensorFlow** (>=2.20.0): Deep learning framework
- **Keras** (>=3.11.3): High-level neural network API
- **scikit-learn** (>=1.7.2): Machine learning utilities
- **Pillow** (>=11.3.0): Image processing
- **matplotlib** (>=3.10.6): Plotting and visualization
- **seaborn** (>=0.13.2): Statistical data visualization
- **numpy** (>=2.3.3): Numerical computing

### Quick start (uv)
```bash
# create and activate venv
uv venv .venv
source .venv/bin/activate

# install dependencies from pyproject/uv.lock
uv sync

# run the training/evaluation entry point
python model.py
```

Explore or iterate in the notebook by opening `model.ipynb`.

### MLflow Project Configuration
The `MLproject` file defines the project structure for MLflow:
- **Docker Environment**: Uses the `mlops-mlflow` Docker image
- **Configurable Parameters**: 
  - `train_dir`, `test_dir`: Data directories
  - `image_height`, `image_width`: Image dimensions (default: 150x150)
  - `batch_size`: Training batch size (default: 20)
  - `epochs`: Number of training epochs (default: 10)
  - `learning_rate`: Model learning rate (default: 0.001)
  - `test_size`: Validation split ratio (default: 0.2)
  - `random_state`: Random seed for reproducibility (default: 42)
  - `output_model`: Model output path (default: "artifacts/model/model.keras")


### Docker Support
The project includes a `Dockerfile` for containerized execution:
- **Base Image**: Python 3.13-slim
- **System Dependencies**: Includes libjpeg62-turbo, zlib1g, libgomp1 for image processing
- **Optimized Build**: Leverages Docker cache by copying dependency files first
- **MLflow Integration**: Works seamlessly with MLflow's Docker environment

Build and run with Docker:
```bash
# Build the Docker image
docker build -t mlops-mlflow .

# Run with MLflow
mlflow run . --build-image

# Run with custom parameters:
mlflow run . --build-image -P epochs=20 -P learning_rate=0.0005
```

### Using MLflow (optional)
- Ensure MLflow is installed via `uv sync`.
- Experiment runs are automatically tracked in the `mlruns/` directory
- To view runs locally, you can launch the UI in another terminal:
```bash
mlflow ui --port 5000
```
- Access the UI at `http://localhost:5000` to view experiment history, compare runs, and manage models

### Next steps
- Add proper dependency management workflow (uv/Poetry/pip) and pin versions
- Implement data loaders and model architecture
- Wire MLflow logging for params, metrics, and artifacts
- Add evaluation script and metrics reporting