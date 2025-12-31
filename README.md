# AI Traffic Counter & Dashboard

This project uses YOLO object detection and a custom PyTorch classifier to count and classify vehicles in a video stream. Results are published via MQTT and visualized in a live dashboard.

## Features

- Detects and classifies vehicles (10 classes) in video using YOLOv8 and ResNet18.
- Tracks vehicles and counts them as they cross a virtual line.
- Publishes live vehicle counts to an MQTT broker (ThingsBoard).
- Saves annotated output video.
- Includes a Streamlit dashboard for real-time monitoring.

## File Overview

- `traffic_counter_mqtt.py` – Main script: detection, classification, MQTT publishing, and video output.
- `dashboard.py` – Streamlit dashboard for live vehicle counts.
- `fast_counter.py` – Fast, simplified counter (no MQTT).
- `traffic_counter.py` – Standalone counter/classifier (no MQTT).
- `train_classifier.py` – Script to train the custom vehicle classifier.
- `my_vehicle_resnet.pth` – Trained PyTorch model weights.
- `yolov8n.pt` – YOLOv8 model weights.
- `traffic.mp4` – Input video (not included).

## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- Ultralytics YOLO
- torchvision
- supervision
- paho-mqtt
- streamlit
- Pillow

## Usage

### 1. Run the Traffic Counter & MQTT Publisher

```sh
python traffic_counter_mqtt.py
```

- This will process `traffic.mp4`, count/classify vehicles, publish counts to MQTT, and save `traffic_output.mp4`.

- Shows live vehicle counts from the MQTT broker.

## Configuration

- Edit `CLASS_NAMES` in the scripts to match your vehicle classes.
- Update `MQTT_BROKER`, `MQTT_TOPIC`, and `ACCESS_TOKEN` as needed.

## Notes

- Make sure `my_vehicle_resnet.pth` and `yolov8n.pt` are present in the project directory.
- The input video should be named `traffic.mp4` or update the path in the scripts.

## License

MIT License