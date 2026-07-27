import streamlit as st
import cv2
from ultralytics import YOLO
import glob
import os
import pandas as pd
from reportlab.pdfgen import canvas

st.title("AI Exam Proctoring System")

role = st.sidebar.selectbox("Select Role", ["Student", "Teacher"])

model = YOLO("yolov8n.pt")

if not os.path.exists("evidence"):
    os.makedirs("evidence")

if not os.path.exists("alerts.txt"):
    open("alerts.txt","w").close()

# ================= STUDENT PANEL =================

if role == "Student":

    st.header("Student Exam Portal")

    name = st.text_input("Student Name")
    student_id = st.text_input("Student ID")
    subject = st.text_input("Subject")

    start_exam = st.button("Start Exam")

    frame_window = st.image([])
    chart = st.line_chart()

    cheating_score = 0
    score_history = []

    if start_exam:

        if name == "" or student_id == "" or subject == "":
            st.error("Please fill all details")

        else:

            st.success(f"Exam Started for {name} ({student_id})")

            cap = cv2.VideoCapture(0)

            screenshot_count = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    st.error("Camera error")
                    break

                results = model(frame)

                person_count = 0
                phone_detected = False

                for r in results:
                    for box in r.boxes:

                        cls = int(box.cls[0])
                        label = model.names[cls]

                        x1,y1,x2,y2 = map(int, box.xyxy[0])

                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                        cv2.putText(frame,label,(x1,y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

                        if label == "person":
                            person_count += 1

                        if label == "cell phone":
                            phone_detected = True

                if person_count > 1:

                    cheating_score += 5

                    st.warning("Multiple People Detected")

                    screenshot_count += 1
                    cv2.imwrite(f"evidence/multiple_{screenshot_count}.png", frame)

                    with open("alerts.txt","a") as f:
                        f.write("Multiple People Detected\n")

                if phone_detected:

                    cheating_score += 4

                    st.error("Phone Detected")

                    screenshot_count += 1
                    cv2.imwrite(f"evidence/phone_{screenshot_count}.png", frame)

                    with open("alerts.txt","a") as f:
                        f.write("Phone Detected\n")

                score_history.append(cheating_score)

                chart.add_rows(pd.DataFrame({"score":[cheating_score]}))

                frame_window.image(frame, channels="BGR")

            cap.release()

            # Generate PDF report
            pdf = canvas.Canvas("exam_report.pdf")
            pdf.drawString(100,750,f"Student Name: {name}")
            pdf.drawString(100,730,f"Student ID: {student_id}")
            pdf.drawString(100,710,f"Subject: {subject}")
            pdf.drawString(100,690,f"Final Cheating Score: {cheating_score}")
            pdf.drawString(100,670,"Detected Alerts:")

            y = 650

            with open("alerts.txt","r") as f:
                alerts = f.readlines()

            for alert in alerts:
                pdf.drawString(120,y,alert.strip())
                y -= 20

            pdf.save()

            st.success("Exam Finished. Report Generated.")

# ================= TEACHER PANEL =================

if role == "Teacher":

    st.header("Teacher Monitoring Dashboard")

    st.subheader("🚨 Live Alerts")

    with open("alerts.txt","r") as f:
        alerts = f.readlines()

    if len(alerts) == 0:
        st.write("No alerts yet")

    for alert in alerts[-10:]:
        st.error(alert)

    st.subheader("📂 Evidence Gallery")

    images = glob.glob("evidence/*.png")

    if len(images) == 0:
        st.write("No evidence yet")

    for img in images[-10:]:
        st.image(img, width=300)

    if os.path.exists("exam_report.pdf"):
        with open("exam_report.pdf","rb") as f:
            st.download_button("Download Exam Report",f,"exam_report.pdf")