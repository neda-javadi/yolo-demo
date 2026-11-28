import os
from pathlib import Path
from threading import Lock

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "24000000")

import cv2
import numpy as np
from flask import Flask, abort, make_response, render_template, request
from waitress import serve


ROOT = Path(__file__).resolve().parent
MAX_REQUEST = 5 * 1024 * 1024
CONFIDENCE = 0.25
WEIGHTS = ROOT / "cfg" / "yolov3-tiny.weights"

if not WEIGHTS.is_file():
    raise SystemExit(f"Model weights are missing: {WEIGHTS}")

labels = (ROOT / "coco.names").read_text(encoding="utf-8").splitlines()
cv2.setNumThreads(2)
model = cv2.dnn.readNetFromDarknet(str(ROOT / "cfg" / "yolov3-tiny.cfg"), str(WEIGHTS))
output_layers = model.getUnconnectedOutLayersNames()
model_lock = Lock()

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST


def annotate(frame):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (320, 320), swapRB=True)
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
            left = max(0, int((center_x - box_width / 2) * width))
            top = max(0, int((center_y - box_height / 2) * height))
            right = min(width - 1, int((center_x + box_width / 2) * width))
            bottom = min(height - 1, int((center_y + box_height / 2) * height))
            if right > left and bottom > top:
                groups.setdefault(class_id, []).append(([left, top, right - left, bottom - top], confidence))

    count = 0
    color = (82, 224, 111)
    for class_id, detections in groups.items():
        boxes, scores = zip(*detections)
        indices = cv2.dnn.NMSBoxes(list(boxes), list(scores), CONFIDENCE, 0.35)
        for index in np.asarray(indices, dtype=int).ravel():
            left, top, box_width, box_height = boxes[index]
            label = f"{labels[class_id]} {scores[index]:.0%}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size, baseline = cv2.getTextSize(label, font, 0.55, 1)
            label_bottom = max(top, text_size[1] + baseline + 6)
            cv2.rectangle(frame, (left, top), (left + box_width, top + box_height), color, 2)
            cv2.rectangle(frame, (left, label_bottom - text_size[1] - baseline - 6),
                          (left + text_size[0] + 8, label_bottom), color, -1)
            cv2.putText(frame, label, (left + 4, label_bottom - baseline - 2),
                        font, 0.55, (15, 32, 23), 1, cv2.LINE_AA)
            count += 1
    return count


@app.get("/")
def index():
    return render_template("demo.html")


@app.post("/detect")
def detect():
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

    height, width = frame.shape[:2]
    scale = min(1, 768 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)

    count = annotate(frame)
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        abort(500)
    response = make_response(encoded.tobytes())
    response.headers.update({
        "Content-Type": "image/jpeg",
        "Cache-Control": "no-store",
        "X-Detections": str(count),
    })
    return response


if __name__ == "__main__":
    serve(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")),
          max_request_body_size=MAX_REQUEST)
