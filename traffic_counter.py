import cv2
import numpy as np
import torch
from ultralytics import YOLO
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image

# --- CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ['SUV', 'bus', 'family sedan', 'fire engine', 'heavy truck', 'jeep', 'minibus', 'racing car', 'taxi', 'truck'] # FILL THIS WITH YOUR EXACT FOLDER NAMES IN ORDER
YOLO_MODEL = 'yolov8n.pt'
MY_MODEL_PATH = 'my_vehicle_resnet.pth'
VIDEO_PATH = 'traffic.mp4'
# ---------------------

def load_custom_classifier():
    # Recreate the exact same model structure
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    
    # Load weights
    model.load_state_dict(torch.load(MY_MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def main():
    # 1. Load Models
    print("Loading models...")
    detector = YOLO(YOLO_MODEL) # The "Spotter"
    classifier = load_custom_classifier() # The "Expert"

    # Preprocessing for the Classifier (Must match training!)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(VIDEO_PATH)

    while cap.isOpened():
        ret, frame = cap.read()
        frame = cv2.resize(frame, (640, 360))

        if not ret: break

        # 2. Run YOLO Detection (Find generic vehicles)
        # Classes: 2=Car, 3=Motorcycle, 5=Bus, 7=Truck (COCO IDs)
        results = detector(frame, classes=[2, 3, 5, 7], verbose=False)
        
        for box in results[0].boxes:
            # Get Box Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # 3. Crop the detected object
            # Clamp coordinates to be within the image frame
            h, w, _ = frame.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            crop = frame[y1:y2, x1:x2]
            
            if crop.size == 0: continue

            # 4. Prepare Crop for PyTorch Classifier
            # Convert BGR (OpenCV) to RGB (PyTorch/PIL)
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            
            input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

            # 5. Classify
            with torch.no_grad():
                outputs = classifier(input_tensor)
                _, preds = torch.max(outputs, 1)
                
                # Get the class name using the index
                specific_label = CLASS_NAMES[preds.item()]
                confidence = torch.nn.functional.softmax(outputs, dim=1)[0][preds.item()].item()

            # 6. Draw on Frame (Only if confidence is high)
            if confidence > 0.6:
                label_text = f"{specific_label} {confidence:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label_text, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                

        
        cv2.imshow('Traffic Analysis', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()