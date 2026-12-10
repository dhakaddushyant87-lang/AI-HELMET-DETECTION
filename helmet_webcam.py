import cv2
from ultralytics import YOLO

# Load helmet detection model
model = YOLO("../models/helmet_baseline.pt")

# Print actual class names
print("Model classes:", model.names)

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

while True:
    ret, frame = cap.read()


    if not ret:
        print("Cannot read webcam")
        break

    # Detect helmet
    results = model(frame, conf=0.40, verbose=False)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Default status
    ignition_status = "CHECK AGAIN"
    status_color = (0, 255, 255)

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:

        detected_classes = []

        for class_id in boxes.cls.cpu().tolist():
            class_name = model.names[int(class_id)]
            class_name = class_name.lower().replace("_", "-").replace(" ", "-")
            detected_classes.append(class_name)

        print("Detected:", detected_classes)

        # Safety first: no-helmet detection locks ignition
        if any("no-helmet" in name for name in detected_classes):
            ignition_status = "IGNITION LOCKED"
            status_color = (0, 0, 255)

        # Unlock only when helmet is detected
        elif any(name == "helmet" for name in detected_classes):
            ignition_status = "IGNITION UNLOCKED"
            status_color = (0, 255, 0)

    # Display ignition status
    cv2.putText(
        annotated_frame,
        ignition_status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    cv2.imshow("AI Helmet Detection System", annotated_frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()