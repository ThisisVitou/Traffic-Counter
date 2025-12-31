import cv2
import torch
import numpy as np
import json
import paho.mqtt.client as mqtt
from ultralytics import YOLO
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import supervision as sv

# --- 1. CONFIGURATION ---
VIDEO_PATH = 'traffic.mp4'       
YOLO_MODEL = 'yolov8n.pt'        
MY_MODEL_PATH = 'my_vehicle_resnet.pth' 
OUTPUT_VIDEO_PATH = 'traffic_output.mp4' # <--- NEW: Output file name

CLASS_NAMES = ['SUV', 'bus', 'family sedan', 'fire engine', 'heavy truck', 'jeep', 'minibus', 'racing car', 'taxi', 'truck']

# --- THINGSBOARD SETTINGS ---
MQTT_BROKER = "mqtt.thingsboard.cloud"  
MQTT_PORT = 1883
MQTT_TOPIC = "v1/devices/me/telemetry" 
ACCESS_TOKEN = "PShTzgEnEZKHCp1lZ3vo" 

# --- 2. SETUP MQTT CONNECTION ---
client = mqtt.Client()
client.username_pw_set(ACCESS_TOKEN) 

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start() 
    print(f"✅ Connected to ThingsBoard at {MQTT_BROKER}")
except Exception as e:
    print(f"❌ Connection Failed: {e}")

# Line Position (0.5 = Middle of screen, 0.8 = Near bottom)
LINE_POSITION_Y = 0.6 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 3. LOAD YOUR CUSTOM PYTORCH EXPERT ---
def load_custom_classifier():
    print(f"Loading custom model to {DEVICE}...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MY_MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

classifier = load_custom_classifier()

# Preprocessing for the Classifier
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 4. INITIALIZE VIDEO & TRACKER ---
model = YOLO(YOLO_MODEL)
tracker = sv.ByteTrack()

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
trace_annotator = sv.TraceAnnotator()

cap = cv2.VideoCapture(VIDEO_PATH)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) # <--- NEW: Get FPS

# --- SETUP VIDEO WRITER ---
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # or use 'XVID'
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
print(f"📼 Recording video to {OUTPUT_VIDEO_PATH}...")

# Define the Counting Line
line_y = int(height * LINE_POSITION_Y)
line_start = sv.Point(0, line_y)
line_end = sv.Point(width, line_y)
line_zone = sv.LineZone(start=line_start, end=line_end)
line_zone_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=1, text_scale=0.5)

vehicle_counts = {name: 0 for name in CLASS_NAMES}
counted_ids = set()

print("🚀 Starting Traffic Monitoring...")

# --- 5. MAIN LOOP ---
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # A. Run YOLO Detection
    results = model(frame, classes=[2, 3, 5, 7], verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # B. Run Tracker
    detections = tracker.update_with_detections(detections)
    
    # C. Check Line Crossing
    crossed_in, crossed_out = line_zone.trigger(detections)
    is_crossing = crossed_in | crossed_out

    # D. Process Each Car
    labels = []
    
    for i, (xyxy, mask, confidence, class_id, tracker_id, data) in enumerate(detections):
        
        # LOGIC: If crossing and not counted
        if is_crossing[i] and tracker_id not in counted_ids:
            
            x1, y1, x2, y2 = map(int, xyxy)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            
            car_crop = frame[y1:y2, x1:x2]
            
            if car_crop.size > 0:
                # 2. RUN PYTORCH CLASSIFIER
                rgb_crop = cv2.cvtColor(car_crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_crop)
                input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    outputs = classifier(input_tensor)
                    _, preds = torch.max(outputs, 1)
                    predicted_class = CLASS_NAMES[preds.item()]
                
                # 3. UPDATE COUNT & DATABASE
                vehicle_counts[predicted_class] += 1
                counted_ids.add(tracker_id)
                
                print(f"🚘 Counted ID #{tracker_id}: {predicted_class}")
                
                # 4. PUBLISH TO MQTT
                payload = json.dumps(vehicle_counts)
                client.publish(MQTT_TOPIC, payload)

        labels.append(f"#{tracker_id}")

    # E. Draw Everything
    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
    line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)

    # Draw stats
    y_off = 30
    for cls, count in vehicle_counts.items():
        if count > 0:
            cv2.putText(annotated_frame, f"{cls}: {count}", (10, y_off), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_off += 30

    # --- SAVE FRAME ---
    out.write(annotated_frame) # <--- Writes the current frame to video

    cv2.imshow("MQTT Traffic Counter", annotated_frame)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
out.release() # <--- Important: Finalizes the video file
cv2.destroyAllWindows()
print("✅ Video saved successfully.")