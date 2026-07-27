import cv2
import time
from ultralytics import YOLO

# ✅ Use PRETRAINED YOLO (IMPORTANT)
model = YOLO("yolov8n.pt")

# Face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

screenshot_count = 0
last_capture_time = 0
cheating_score = 0

while True:

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    frame_center = frame.shape[1] / 2

    # 🔥 YOLO DETECTION
    results = model(frame, conf=0.3)

    person_count = 0
    phone_detected = False

    for r in results:
        for box in r.boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls]

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # 👤 Count persons
            if label == "person":
                person_count += 1

            # 📱 Phone detection (FIXED)
            if label == "cell phone":
                phone_detected = True

    # 🚨 PHONE ALERT
    if phone_detected:
        cv2.putText(frame, "📱 PHONE DETECTED!", (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cheating_score += 5

    # 🚨 MULTIPLE PEOPLE
    if person_count > 1:
        cv2.putText(frame, "👥 MULTIPLE PEOPLE DETECTED!", (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cheating_score += 5

    # 👤 Face + head movement
    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        center_x = x + w/2

        if center_x < frame_center - 50:
            cv2.putText(frame, "Looking LEFT", (30,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
            cheating_score += 1

        elif center_x > frame_center + 50:
            cv2.putText(frame, "Looking RIGHT", (30,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
            cheating_score += 1

        else:
            cv2.putText(frame, "Looking CENTER", (30,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

    # 🚨 No student
    if len(faces) == 0:
        cv2.putText(frame, "No Student Detected!", (30,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
        cheating_score += 3

    # 📊 Score
    cv2.putText(frame, f"Cheating Score: {cheating_score}",
                (30, 230), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0),2)

    # 🚦 Status
    if cheating_score > 15:
        cv2.putText(frame, "STATUS: HIGH RISK", (30,280),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

        current_time = time.time()
        if current_time - last_capture_time > 3:
            filename = f"evidence_{screenshot_count}.png"
            cv2.imwrite(filename, frame)
            print("Captured:", filename)
            screenshot_count += 1
            last_capture_time = current_time

    elif cheating_score > 7:
        cv2.putText(frame, "STATUS: SUSPICIOUS", (30,280),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,165,255),2)

    else:
        cv2.putText(frame, "STATUS: NORMAL", (30,280),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

    cv2.imshow("AI Exam Monitoring System", frame)

    # 🛑 Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()