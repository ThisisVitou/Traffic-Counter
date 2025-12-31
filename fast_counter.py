import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import supervision as sv

# --- CONFIGURATION ---
VIDEO_PATH = 'traffic.mp4'
YOLO_MODEL = 'yolov8n.pt'
MY_MODEL_PATH = 'my_vehicle_resnet.pth'
CLASS_NAMES = ['SUV', 'bus', 'family sedan', 'fire engine', 'heavy truck', 'jeep', 'minibus', 'racing car', 'taxi', 'truck'] # Update with your 10 classes
LINE_Y_POSITION = 0.6  # The line is at 60% of the screen height
CONFIDENCE_THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- LOAD YOUR PYTORCH EXPERT ---
def load_custom_classifier():
    print(f"Loading custom model to {DEVICE}...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MY_MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

classifier = load_custom_classifier()

# Preprocessing (Must match your training)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- SETUP TRACKER & DETECTOR ---
# We use YOLO just to find "vehicles" (classes 2,3,5,7 in COCO)
model = YOLO(YOLO_MODEL)
tracker = sv.ByteTrack() 
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# Store counts
vehicle_counts = {name: 0 for name in CLASS_NAMES}
# Keep track of which IDs we have already counted to avoid double counting
counted_ids = set()

# --- MAIN LOOP ---
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the Line (Left to Right)
line_y = int(height * LINE_Y_POSITION)
line_start = sv.Point(0, line_y)
line_end = sv.Point(width, line_y)
line_zone = sv.LineZone(start=line_start, end=line_end)

# Output Video (Optional)
# out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. YOLO Detection (Fast)
    results = model(frame, classes=[2, 3, 5, 7], verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # 2. Update Tracker (Assign IDs)
    detections = tracker.update_with_detections(detections)
    
    # 3. Check Line Crossing
    crossed_in, crossed_out = line_zone.trigger(detections)
    
    # Combined crossing list (True if crossed either way)
    is_crossing = crossed_in | crossed_out

    # 4. Processing Loop
    labels = []
    for i, (xyxy, _, _, class_id, tracker_id, _) in enumerate(detections):
        
        # Check if this specific car just crossed the line
        if is_crossing[i] and tracker_id not in counted_ids:
            
            # --- THE "EXPENSIVE" PART (Only runs once per car!) ---
            
            # A. Crop the car
            x1, y1, x2, y2 = map(int, xyxy)
            # Clip to frame
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            car_crop = frame[y1:y2, x1:x2]
            
            if car_crop.size > 0:
                # B. Prepare for PyTorch
                rgb_crop = cv2.cvtColor(car_crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_crop)
                input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
                
                # C. Classify
                with torch.no_grad():
                    outputs = classifier(input_tensor)
                    _, preds = torch.max(outputs, 1)
                    predicted_class = CLASS_NAMES[preds.item()]
                
                # D. Update Count
                vehicle_counts[predicted_class] += 1
                counted_ids.add(tracker_id)
                print(f"Counted ID {tracker_id}: {predicted_class}")

        # Setup label for display
        labels.append(f"#{tracker_id}")

    # 5. Drawing
    # Draw Line
    cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 2)
    
    # Draw Tracks
    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    
    # Draw Counter Overlay
    y_offset = 30
    for cls, count in vehicle_counts.items():
        text = f"{cls}: {count}"
        cv2.putText(annotated_frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30

    cv2.imshow("Fast Traffic Counter", annotated_frame)
    # out.write(annotated_frame) # Uncomment to save video

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
# out.release()
cv2.destroyAllWindows()