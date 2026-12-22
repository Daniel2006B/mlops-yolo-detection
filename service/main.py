import hashlib
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from PIL.Image import open as pil_open
from ultralytics import YOLO


MODEL_PATH = Path("/app/models/best.pt")
RESULTS = Path("/app/output")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
CONF = 0.25
IMG_SIZE = 416
model_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as stream:
        app.state.model_id = hashlib.file_digest(stream, "sha256").hexdigest()
    app.state.model = YOLO(str(MODEL_PATH))
    yield


app = FastAPI(title="Construction PPE API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_sha256": app.state.model_id}


def decode_image(raw: bytes) -> Image.Image:
    try:
        with pil_open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Only JPEG and PNG are supported")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Too many pixels")
            return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Too many pixels") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(422, "Cannot decode image") from exc


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 8 MiB")
    image = decode_image(raw)
    with model_lock:
        result = app.state.model.predict(
            image, device="cpu", imgsz=IMG_SIZE, conf=CONF, verbose=False
        )[0]

    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        detections.append({
            "class_id": class_id,
            "class_name": result.names[class_id],
            "confidence": float(box.conf.item()),
            "xyxy": box.xyxy[0].tolist(),
        })

    request_id = uuid4().hex
    response = {
        "request_id": request_id,
        "image_sha256": hashlib.sha256(raw).hexdigest(),
        "model_sha256": app.state.model_id,
        "width": image.width,
        "height": image.height,
        "confidence_threshold": CONF,
        "imgsz": IMG_SIZE,
        "detections": detections,
    }
    temporary = RESULTS / f"{request_id}.tmp"
    temporary.write_text(json.dumps(response), encoding="utf-8")
    os.replace(temporary, RESULTS / f"{request_id}.json")
    return response
