import tkinter as tk
import cv2
from ultralytics import YOLO

cap = None
running = False
cheating_score = 0
screenshot_count = 0

# Load YOLO model
model = YOLO("yolov8n.pt")


def start_exam():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True
    monitor()


def stop_exam():
    global running, cap
    running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()


def monitor():
    global running, cheating_score, screenshot_count

    if running:

        ret, frame = cap.read()
        if not ret:
            return

        frame_height, frame_width = frame.shape[:2]
        frame_center = frame_width // 2

        results = model(frame)

        person_count = 0
        phone_detected = False

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])
                label = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(frame,label,(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

                if label == "person":

                    person_count += 1

                    person_center = (x1 + x2) // 2

                    if person_center < frame_center - 80:
                        direction = "Looking LEFT"

                    elif person_center > frame_center + 80:
                        direction = "Looking RIGHT"

                    else:
                        direction = "Looking CENTER"

                    cv2.putText(frame,direction,(30,50),
                                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

                if label == "cell phone":
                    phone_detected = True

        if person_count > 1:

            cv2.putText(frame,"MULTIPLE PEOPLE DETECTED",(30,100),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            cheating_score += 5

            screenshot_count += 1
            cv2.imwrite(f"multiple_people_{screenshot_count}.png", frame)

        if phone_detected:

            cv2.putText(frame,"PHONE DETECTED",(30,150),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            cheating_score += 4

            screenshot_count += 1
            cv2.imwrite(f"phone_cheating_{screenshot_count}.png", frame)

        cv2.putText(frame,f"Cheating Score: {cheating_score}",
                    (30,200),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

        cv2.imshow("AI Exam Monitoring", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_exam()

        window.after(10, monitor)


window = tk.Tk()
window.title("AI Exam Monitoring System")
window.geometry("300x200")

title = tk.Label(window,text="AI Exam Monitoring",font=("Arial",16))
title.pack(pady=20)

start_button = tk.Button(window,text="Start Exam",command=start_exam)
start_button.pack(pady=10)

stop_button = tk.Button(window,text="Stop Exam",command=stop_exam)
stop_button.pack(pady=10)

window.mainloop()