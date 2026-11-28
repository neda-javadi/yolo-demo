# YOLO Webcam

The desktop app (`main.py`) uses OpenCV and YOLOv3. The browser demo offers Open Images MobileNet SSD for broader detection and YOLOv3 Tiny for faster detection on a CPU.

## Demo on a phone

On the project PC, in PowerShell, install the two web packages into the existing desktop environment and start the demo:

```powershell
.\venv\Scripts\python.exe -m pip install "Flask>=3.1.3,<4" "waitress>=3.0.2,<4"
.\venv\Scripts\python.exe .\prepare_demo_model.py
$env:HOST = '0.0.0.0'
.\venv\Scripts\python.exe .\web_demo.py
```

Keep PowerShell open. Connect the phone to the same Wi-Fi network and open `http://<PC-Wi-Fi-IPv4>:8000` in the phone browser. Use **عکس بگیر** to take a photo or **انتخاب از گالری** to choose one. Live preview requires HTTPS on a phone. The web app reads `cfg/yolov3-tiny.weights`.

**تشخیص گسترده** is the default when the Open Images model is installed. It enables all 601 labels from TensorFlow's Open Images V4 label map, including dolls and mirrors. **تشخیص سریع (YOLO)** uses the original YOLO model. Run the preparation command once to download the extra model for local use. The Docker build prepares it automatically.

## Demo with a Railway link

Push the web demo files to GitHub and deploy that repository to Railway. The `Dockerfile` installs the web dependencies and downloads the model weights, so the `.weights` files can stay out of Git. The service listens on Railway's `PORT`. Create a public domain using **Settings → Networking → Generate Domain**. Open the HTTPS domain directly in Safari or Chrome, tap **شروع دوربین زنده**, and allow camera access when prompted. Photos and live frames are processed in memory.
