FROM python:3.12-slim

WORKDIR /app
ENV HOST=0.0.0.0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY web_demo.py prepare_demo_model.py coco.names ./
COPY templates/ templates/
COPY cfg/yolov3-tiny.cfg cfg/open-images.labels.json cfg/
RUN python -c "from urllib.request import Request, urlopen; from hashlib import sha256; from pathlib import Path; request = Request('https://pjreddie.com/media/files/yolov3-tiny.weights', headers={'User-Agent': 'curl/8.0'}); data = urlopen(request, timeout=60).read(); assert sha256(data).hexdigest() == 'dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c'; Path('cfg/yolov3-tiny.weights').write_bytes(data)"
RUN python prepare_demo_model.py

CMD ["python", "web_demo.py"]
