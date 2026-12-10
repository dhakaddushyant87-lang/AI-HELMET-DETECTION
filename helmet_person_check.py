
from ultralytics import YOLO
import cv2
from collections import deque

# Load both AI models
helmet_model = YOLO("models/helmet_baseline.pt")
person_model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

# Require 5 consistent frames before changing status
recent_status = deque(maxlen=5)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect people
    person_results = person_model(
        frame, classes=[0], conf=0.5, verbose=False
    )

    # Detect helmets and no-helmets
    helmet_results = helmet_model(
        frame, conf=0.5, verbose=False
    )

    people = person_results[0].boxes
    helmet_boxes = helmet_results[0].boxes

    person_wearing_helmet = False
    person_without_helmet = False

    for person in people:
        px1, py1, px2, py2 = map(
            int, person.xyxy[0].tolist()
        )

        person_width = px2 - px1
        person_height = py2 - py1

        # Approximate head area: upper 40% of person box
        hx1 = px1 + int(person_width * 0.20)
        hx2 = px2 - int(person_width * 0.20)
        hy1 = py1
        hy2 = py1 + int(person_height * 0.40)

        cv2.rectangle(
            frame, (hx1, hy1), (hx2, hy2),
            (255, 255, 0), 2
        )

        for box in helmet_boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0])
            class_name = helmet_model.names[class_id].lower()

            # Check whether detection center is in head area
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            inside_head = (
                hx1 <= cx <= hx2 and
                hy1 <= cy <= hy2
            )

            if inside_head:
                if class_name == "helmet":
                    person_wearing_helmet = True

                elif class_name in ["no-helmet", "no_helmet"]:
                    person_without_helmet = True

    # Decide current frame status
    if person_wearing_helmet and not person_without_helmet:
        current_status = "IGNITION UNLOCKED"

    elif person_without_helmet:
        current_status = "IGNITION LOCKED"

    else:
        current_status = "PLEASE RECHECK"

    recent_status.append(current_status)

    # Require all 5 recent frames to agree
    if len(recent_status) == 5 and len(set(recent_status)) == 1:
        final_status = current_status
    else:
        final_status = "PLEASE RECHECK"

    if final_status == "IGNITION UNLOCKED":
        color = (0, 255, 0)
    elif final_status == "IGNITION LOCKED":
        color = (0, 0, 255)
    else:
        color = (0, 165, 255)

    cv2.putText(
        frame,
        final_status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Person + Helmet Verification", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
