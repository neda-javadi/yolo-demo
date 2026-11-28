import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "24000000")

import cv2
import numpy as np
from flask import Flask, abort, jsonify, make_response, render_template, request
from waitress import serve


ROOT = Path(__file__).resolve().parent
MAX_REQUEST = 5 * 1024 * 1024
CONFIDENCE = 0.38
WEIGHTS = ROOT / "cfg" / "yolov3-tiny.weights"
OPEN_IMAGES_GRAPH = ROOT / "cfg" / "open-images.pb"
OPEN_IMAGES_CONFIG = ROOT / "cfg" / "open-images.pbtxt"
OPEN_IMAGES_LABELS = json.loads((ROOT / "cfg" / "open-images.labels.json").read_text(encoding="utf-8"))
OPEN_IMAGES_THRESHOLDS = {"11": 0.38, "29": 0.21, "318": 0.28, "575": 0.32}

if not WEIGHTS.is_file():
    raise SystemExit(f"Model weights are missing: {WEIGHTS}")

labels = (ROOT / "coco.names").read_text(encoding="utf-8").strip().splitlines()
cv2.setNumThreads(2)
model = cv2.dnn.readNetFromDarknet(str(ROOT / "cfg" / "yolov3-tiny.cfg"), str(WEIGHTS))
output_layers = model.getUnconnectedOutLayersNames()
model_lock = Lock()

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST


def contained_fraction(box, other):
    left, top, width, height = box
    other_left, other_top, other_width, other_height = other
    overlap_width = max(0, min(left + width, other_left + other_width) - max(left, other_left))
    overlap_height = max(0, min(top + height, other_top + other_height) - max(top, other_top))
    return overlap_width * overlap_height / (width * height)


def find_objects(frame, input_size):
    height, width = frame.shape[:2]
    scale = input_size / max(height, width)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    pad_left = (input_size - scaled_width) // 2
    pad_top = (input_size - scaled_height) // 2
    resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size, input_size, 3), 127, dtype=np.uint8)
    padded[pad_top:pad_top + scaled_height, pad_left:pad_left + scaled_width] = resized
    blob = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
    with model_lock:
        model.setInput(blob)
        outputs = model.forward(output_layers)

    groups = {}
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence <= CONFIDENCE:
                continue

            center_x, center_y, box_width, box_height = detection[:4]
            left = max(0, round(((center_x - box_width / 2) * input_size - pad_left) * width / scaled_width))
            top = max(0, round(((center_y - box_height / 2) * input_size - pad_top) * height / scaled_height))
            right = min(width - 1, round(((center_x + box_width / 2) * input_size - pad_left) * width / scaled_width))
            bottom = min(height - 1, round(((center_y + box_height / 2) * input_size - pad_top) * height / scaled_height))
            if right > left and bottom > top:
                groups.setdefault(class_id, []).append(([left, top, right - left, bottom - top], confidence))

    objects = []
    for class_id, detections in groups.items():
        boxes, scores = zip(*detections)
        indices = cv2.dnn.NMSBoxes(list(boxes), list(scores), CONFIDENCE, 0.35)
        kept = []
        for index in sorted(np.asarray(indices, dtype=int).ravel(), key=scores.__getitem__, reverse=True):
            box = boxes[index]
            if any(contained_fraction(box, previous) >= 0.9 for previous in kept):
                continue
            kept.append(box)
            objects.append((box, labels[class_id], scores[index]))
    return objects


def draw_objects(frame, objects):
    color = (190, 123, 250)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for (left, top, box_width, box_height), name, confidence in objects:
        label = f"{name} {confidence:.0%}"
        text_size, baseline = cv2.getTextSize(label, font, 0.55, 1)
        label_bottom = max(top, text_size[1] + baseline + 6)
        cv2.rectangle(frame, (left, top), (left + box_width, top + box_height), color, 2)
        cv2.rectangle(frame, (left, label_bottom - text_size[1] - baseline - 6),
                      (left + text_size[0] + 8, label_bottom), color, -1)
        cv2.putText(frame, label, (left + 4, label_bottom - baseline - 2),
                    font, 0.55, (45, 17, 72), 1, cv2.LINE_AA)


@lru_cache(maxsize=1)
def open_images_model():
    return cv2.dnn.readNetFromTensorflow(str(OPEN_IMAGES_GRAPH), str(OPEN_IMAGES_CONFIG))


def open_images_ready():
    return OPEN_IMAGES_GRAPH.is_file() and OPEN_IMAGES_CONFIG.is_file()


def find_open_images_objects(frame, props_only=False):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True)
    with model_lock:
        model = open_images_model()
        model.setInput(blob)
        detections = model.forward().reshape(-1, 7)

    objects = []
    for detection in detections:
        class_id = str(int(detection[1]))
        label = OPEN_IMAGES_LABELS.get(class_id)
        confidence = float(detection[2])
        if props_only and class_id not in OPEN_IMAGES_THRESHOLDS:
            continue
        if label is None or confidence < OPEN_IMAGES_THRESHOLDS.get(class_id, 0.30):
            continue
        left = max(0, round(float(detection[3]) * width))
        top = max(0, round(float(detection[4]) * height))
        right = min(width - 1, round(float(detection[5]) * width))
        bottom = min(height - 1, round(float(detection[6]) * height))
        if right > left and bottom > top:
            objects.append(([left, top, right - left, bottom - top], label, confidence))
    return objects


@app.get("/")
def index():
    return render_template("demo.html", expanded_available=open_images_ready())


@app.post("/detect")
def detect():
    target = request.args.get("target")
    use_open_images = target in {"expanded", "props"}
    if use_open_images and not open_images_ready():
        abort(503)
    if request.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
        abort(415)
    payload = request.get_data(cache=False)
    if not payload:
        abort(400)

    try:
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        abort(400)
    if frame is None:
        abort(400)

    live_mode = request.args.get("mode") == "live"
    height, width = frame.shape[:2]
    scale = min(1, (384 if live_mode else 768) / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)

    if use_open_images:
        objects = find_open_images_objects(frame, props_only=target == "props")
    else:
        objects = find_objects(frame, 320 if live_mode else 416)
    if live_mode:
        height, width = frame.shape[:2]
        response = jsonify(detections=[
            {"box": [left / width, top / height, box_width / width, box_height / height],
             "label": name, "confidence": round(confidence * 100)}
            for (left, top, box_width, box_height), name, confidence in objects
        ])
        response.headers["Cache-Control"] = "no-store"
        return response

    draw_objects(frame, objects)
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        abort(500)
    response = make_response(encoded.tobytes())
    response.headers.update({
        "Content-Type": "image/jpeg",
        "Cache-Control": "no-store",
        "X-Detections": str(len(objects)),
    })
    return response


if __name__ == "__main__":
    serve(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")),
          max_request_body_size=MAX_REQUEST)
