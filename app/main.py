import io
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        # dotenv is optional in containerized envs where vars are injected
        pass


def build_model_uri() -> str:
    model_name = os.getenv("MODEL_NAME")
    model_version = os.getenv("MODEL_VERSION")
    if not model_name or not model_version:
        raise RuntimeError("MODEL_NAME and MODEL_VERSION must be set in environment variables")
    return f"models:/{model_name}/{model_version}"


def load_registered_model():
    """
    Load a model from MLflow Model Registry using the URI models:/<name>/<version>.
    Prefer loading the native Keras model to keep the predict signature consistent
    with training (expects Numpy arrays shaped (N, H, W, C)). Fallback to pyfunc.
    """
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    uri = build_model_uri()

    # Try TensorFlow/Keras flavor first
    try:
        import mlflow.keras

        return mlflow.keras.load_model(uri)
    except Exception:
        # Fallback to pyfunc
        import mlflow.pyfunc

        return mlflow.pyfunc.load_model(uri)


def preprocess_image(file_bytes: bytes, image_height: int = 150, image_width: int = 150) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img = img.convert("RGB")
            img = img.resize((image_width, image_height))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  # shape: (1, H, W, C)
    return arr


model = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    load_env()
    try:
        model = load_registered_model()
    except Exception as e:
        # Surface startup failure clearly
        raise RuntimeError(f"Failed to load model from MLflow: {e}")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/ready")
def ready() -> JSONResponse:
    return JSONResponse({"ready": bool(model is not None)})


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    content = await file.read()
    x = preprocess_image(content, image_height=150, image_width=150)

    # Two possibilities: keras model with predict(), or pyfunc with predict()
    try:
        y = model.predict(x)
    except Exception:
        # For pyfunc, ensure input shape is acceptable (often expects pandas or numpy)
        try:
            y = model.predict(x)  # best-effort, same array
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Ensure we extract scalar probability
    prob = float(np.squeeze(y))
    label = "Dog" if prob >= 0.5 else "Cat"
    return JSONResponse({"label": label, "probability": prob})


