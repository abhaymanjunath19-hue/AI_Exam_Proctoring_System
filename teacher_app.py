import streamlit as st
import json
import os
import time

st.title("👨‍🏫 Teacher Dashboard")

st.subheader("📡 Live Alerts")

placeholder = st.empty()

last_alert = ""

while True:

    if os.path.exists("alert.json"):
        try:
            with open("alert.json", "r") as f:
                data = json.load(f)

                alert_text = f"""
🚨 {data['alert']}
👤 {data['student']}
⏰ {data['time']}
"""

                if alert_text != last_alert:
                    placeholder.error(alert_text)
                    last_alert = alert_text

        except:
            placeholder.success("No alerts")

    else:
        placeholder.success("No alerts")

    time.sleep(1)