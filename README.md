## MLFlow MLOps Starter

A minimal repository to start tracking an image classification experiment (cats vs dogs) with MLflow.

### Project layout
- `main.py`: entry point for training/evaluation
- `model.ipynb`: exploratory notebook for prototyping
- `training_set/`: training images organized by class
- `test_set/`: test images organized by class
- `pyproject.toml`: project metadata and dependencies

### Prerequisites
- Python 3.12+ recommended
- `uv` for dependency management (uses `pyproject.toml` / `uv.lock`)
- MLflow listed as a dependency

### Quick start (uv)
```bash
# create and activate venv
uv venv .venv
source .venv/bin/activate

# install dependencies from pyproject/uv.lock
uv sync

# run the training/evaluation entry point
python main.py
```

Explore or iterate in the notebook by opening `model.ipynb`.

### Using MLflow (optional)
- Ensure MLflow is installed via `uv sync`.
- To view runs locally, you can launch the UI in another terminal:
```bash
mlflow ui --port 5000
```

### Next steps
- Add proper dependency management workflow (uv/Poetry/pip) and pin versions
- Implement data loaders and model architecture
- Wire MLflow logging for params, metrics, and artifacts
- Add evaluation script and metrics reporting


