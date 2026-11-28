# YOLO Webcam

The desktop app (`main.py`) uses OpenCV and YOLOv3. The browser demo uses YOLOv3 Tiny so it can process photos more quickly on a CPU.

## Demo on a phone

On the project PC, in PowerShell, install the two web packages into the existing desktop environment and start the demo:

```powershell
.\venv\Scripts\python.exe -m pip install "Flask>=3.1.3,<4" "waitress>=3.0.2,<4"
$env:HOST = '0.0.0.0'
.\venv\Scripts\python.exe .\web_demo.py
```

Keep PowerShell open. Connect the phone to the same Wi-Fi network and open `http://<PC-Wi-Fi-IPv4>:8000` in the phone browser. Use **عکس بگیر** to take a photo or **انتخاب از گالری** to choose one. Live preview requires HTTPS on a phone. The web app reads `cfg/yolov3-tiny.weights`.

## Demo with a Railway link

Push the web demo files to GitHub and deploy that repository to Railway. The `Dockerfile` installs the web dependencies and downloads the model weights, so the `.weights` files can stay out of Git. The service listens on Railway's `PORT`. Create a public domain using **Settings → Networking → Generate Domain**. Open the HTTPS domain directly in Safari or Chrome, tap **شروع دوربین زنده**, and allow camera access when prompted. Photos and live frames are processed in memory.
