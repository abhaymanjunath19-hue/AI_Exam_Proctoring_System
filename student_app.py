import streamlit as st
import cv2
from ultralytics import YOLO
import time
import os
import json

st.title("🎓 AI Exam Monitoring System")

name = st.text_input("Student Name")
student_id = st.text_input("Student ID")
subject = st.text_input("Subject")

run = st.checkbox("Start Exam")

# ✅ YOLO pretrained
model = YOLO("yolov8n.pt")

# ✅ Face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

frame_window = st.image([])

# 🔥 Alert system with cooldown
last_alert_time = 0

def send_alert(message):
    global last_alert_time
    current_time = time.time()

    if current_time - last_alert_time > 3:  # cooldown
        data = {
            "alert": message,
            "student": name,
            "time": time.strftime("%H:%M:%S")
        }
        with open("alert.json", "w") as f:
            json.dump(data, f)

        last_alert_time = current_time

cap = cv2.VideoCapture(0)

if run:

    if name == "" or student_id == "" or subject == "":
        st.error("Enter all details")

    else:

        st.success(f"Exam Started for {name}")

        cheating_score = 0

        while True:

            ret, frame = cap.read()
            if not ret:
                break

            # 🔥 YOLO detection
            results = model(frame, conf=0.3)

            person_count = 0
            phone_detected = False

            for r in results:
                for box in r.boxes:

                    cls = int(box.cls[0])
                    label = model.names[cls]

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
                    cv2.putText(frame,label,(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

                    if label == "person":
                        person_count += 1

                    if label == "cell phone":
                        phone_detected = True

            # 🚨 Phone
            if phone_detected:
                st.error("📱 Phone Detected!")
                cheating_score += 5
                send_alert("📱 Phone Detected!")

            # 🚨 Multiple people
            if person_count > 1:
                st.warning("👥 Multiple People Detected!")
                cheating_score += 5
                send_alert("👥 Multiple People Detected!")

            # 👀 FACE + HEAD MOVEMENT
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            frame_center = frame.shape[1] / 2

            for (x, y, w, h) in faces:

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

                center_x = x + w/2

                if center_x < frame_center - 50:
                    cv2.putText(frame, "Looking LEFT", (30,80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
                    send_alert("👀 Looking LEFT")

                elif center_x > frame_center + 50:
                    cv2.putText(frame, "Looking RIGHT", (30,80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
                    send_alert("👀 Looking RIGHT")

                else:
                    cv2.putText(frame, "Looking CENTER", (30,80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

            # 📊 Score
            cv2.putText(frame, f"Score: {cheating_score}",
                        (30,130), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            # 🚦 Status
            if cheating_score > 15:
                cv2.putText(frame, "HIGH RISK", (30,180),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            elif cheating_score > 7:
                cv2.putText(frame, "SUSPICIOUS", (30,180),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,165,255),2)
            else:
                cv2.putText(frame, "NORMAL", (30,180),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            frame_window.image(frame, channels="BGR")