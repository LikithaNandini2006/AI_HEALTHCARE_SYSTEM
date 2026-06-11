from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


st.set_page_config(
    page_title="AI Healthcare System",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_css() -> None:
    css_path = BASE_DIR / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


def diabetes_risk_score(
    pregnancies: int,
    glucose: int,
    blood_pressure: int,
    skin_thickness: int,
    insulin: int,
    bmi: float,
    pedigree: float,
    age: int,
) -> tuple[int, str, list[str]]:
    score = 0
    reasons: list[str] = []

    checks = [
        (glucose >= 160, 24, "High glucose"),
        (glucose >= 126, 14, "Elevated fasting glucose"),
        (bmi >= 35, 16, "High BMI"),
        (bmi >= 30, 10, "Elevated BMI"),
        (blood_pressure >= 140, 10, "High blood pressure"),
        (age >= 55, 10, "Age risk factor"),
        (age >= 40, 6, "Moderate age risk"),
        (pedigree >= 0.8, 10, "Family history indicator"),
        (insulin >= 200, 8, "Elevated insulin"),
        (pregnancies >= 5, 5, "Pregnancy history risk"),
        (skin_thickness >= 35, 4, "Skinfold marker"),
    ]
    for passed, points, reason in checks:
        if passed:
            score += points
            reasons.append(reason)

    score = int(np.clip(score, 5, 96))
    label = "High" if score >= 60 else "Medium" if score >= 35 else "Low"
    return score, label, reasons or ["Vitals are within the lower-risk range"]


def triage(symptoms: str, pulse: int, spo2: int, temperature: float, systolic_bp: int) -> tuple[str, str]:
    text = symptoms.lower()
    emergency_words = ["chest pain", "stroke", "unconscious", "seizure", "severe bleeding"]
    urgent_words = ["shortness", "breath", "high fever", "dizziness", "severe headache"]

    if any(word in text for word in emergency_words) or spo2 < 90 or systolic_bp >= 180:
        return "Emergency", "Move patient to emergency care, alert duty doctor, and start vital monitoring."
    if any(word in text for word in urgent_words) or pulse > 120 or temperature >= 103 or spo2 < 94:
        return "Urgent", "Schedule priority consultation and run basic diagnostic checks."
    return "Routine", "Book normal consultation and provide home-care guidance."


def resource_status(row: pd.Series) -> str:
    if row["available"] <= row["critical_level"]:
        return "Critical"
    if row["available"] <= row["critical_level"] * 1.5:
        return "Watch"
    return "Healthy"


def patient_summary(row: pd.Series) -> str:
    return (
        f"Patient: {row['name']} ({row['patient_id']}), Age: {row['age']}, "
        f"Gender: {row['gender']}, Condition: {row['condition']}, Risk: {row['risk']}, "
        f"Status: {row['status']}, Last visit: {row['last_visit']}."
    )


def send_patient_notification(
    phone_number: str,
    message: str,
    channel: str,
    account_sid: str = "",
    auth_token: str = "",
    sms_from: str = "",
    whatsapp_from: str = "",
) -> tuple[bool, str]:
    account_sid = account_sid or os.getenv("TWILIO_ACCOUNT_SID", "")
    auth_token = auth_token or os.getenv("TWILIO_AUTH_TOKEN", "")
    sms_from = sms_from or os.getenv("TWILIO_SMS_FROM", "")
    whatsapp_from = whatsapp_from or os.getenv("TWILIO_WHATSAPP_FROM", "")
    clean_phone = phone_number.strip()

    if not account_sid or not auth_token:
        return False, "Twilio Account SID and Auth Token are required. Enter them in the Twilio credentials section."

    try:
        from twilio.rest import Client
    except ImportError:
        return False, "Twilio package is not installed. Install twilio to send real SMS/WhatsApp messages."

    client = Client(account_sid, auth_token)
    if channel == "WhatsApp":
        if not whatsapp_from:
            return False, "TWILIO_WHATSAPP_FROM missing. Example: whatsapp:+14155238886"
        sender = whatsapp_from
        receiver = clean_phone if clean_phone.startswith("whatsapp:") else f"whatsapp:{clean_phone}"
    else:
        if not sms_from:
            return False, "TWILIO_SMS_FROM missing. Add your Twilio phone number."
        sender = sms_from
        receiver = clean_phone

    sent = client.messages.create(body=message, from_=sender, to=receiver)
    return True, f"Message sent. SID: {sent.sid}"


def render_pie(title: str, frame: pd.DataFrame, names: str, values: str = "count") -> None:
    st.plotly_chart(
        px.pie(frame, names=names, values=values, hole=0.48, title=title),
        use_container_width=True,
    )


def counts_frame(series: pd.Series, name: str) -> pd.DataFrame:
    frame = series.value_counts().reset_index()
    frame.columns = [name, "count"]
    return frame


load_css()

patients = read_csv("patients.csv")
doctors = read_csv("doctors.csv")
appointments = read_csv("appointments.csv")
resources = read_csv("hospital_resources.csv")
diseases = read_csv("disease_dataset.csv")
resources["status"] = resources.apply(resource_status, axis=1)
appointments["date"] = pd.to_datetime(appointments["date"]).dt.date
if "appointments_df" not in st.session_state:
    st.session_state.appointments_df = appointments.copy()
appointments = st.session_state.appointments_df
if "emergency_alerts" not in st.session_state:
    st.session_state.emergency_alerts = []

nav_sections = [
    "Dashboard",
    "Disease",
    "Appointments",
    "Emergency",
    "Resources",
    "Notify",
    "Assistant",
    "Reports",
]

critical_resources = resources[resources["status"] == "Critical"]
high_risk_patients = patients[patients["risk"] == "High"]
today_appointments = appointments[
    (appointments["date"] == date.today()) & (appointments["status"] == "Confirmed")
]

st.markdown(
    """
    <div class="hero">
      <h1>AI Healthcare System</h1>
      <p>Hospital operations dashboard for patient risk, disease triage, doctor scheduling,
      resources, alerts, and quick clinical assistance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "section" not in st.session_state:
    st.session_state.section = nav_sections[0]
if st.session_state.section not in nav_sections:
    st.session_state.section = nav_sections[0]

section = st.radio(
    "Pages",
    nav_sections,
    index=nav_sections.index(st.session_state.section),
    horizontal=True,
    label_visibility="collapsed",
)
st.session_state.section = section

alerts: list[tuple[str, str]] = []
if not critical_resources.empty:
    alerts.append(
        (
            "Critical Resource",
            "Low stock: " + ", ".join(critical_resources["resource"].head(3).tolist()),
        )
    )
if not high_risk_patients.empty:
    alerts.append(("High Risk Cases", f"{len(high_risk_patients)} patients need review today"))
if not today_appointments.empty:
    alerts.append(("Appointments", f"{len(today_appointments)} confirmed visits today"))

if alerts:
    alert_cols = st.columns(min(3, len(alerts)))
    for col, (title, message) in zip(alert_cols, alerts[:3]):
        with col:
            st.warning(f"**{title}**\n\n{message}")

if section == "Dashboard":
    admitted = patients[patients["status"].isin(["Admitted", "ICU", "Observation"])].shape[0]
    high_risk = len(high_risk_patients)
    confirmed_today = len(today_appointments)
    critical_resource_count = len(critical_resources)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Patients", admitted, "+3 today")
    col2.metric("High Risk Cases", high_risk, "Needs review")
    col3.metric("Today's Appointments", confirmed_today)
    col4.metric("Critical Resources", critical_resource_count)

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Patient Overview")
        st.dataframe(patients, use_container_width=True, hide_index=True)
    with right:
        render_pie("Risk Mix", counts_frame(patients["risk"], "risk"), "risk")

    chart1, chart2, chart3 = st.columns(3)
    with chart1:
        render_pie("Patient Status", counts_frame(patients["status"], "status"), "status")
    with chart2:
        render_pie("Doctor Availability", counts_frame(doctors["availability"], "availability"), "availability")
    with chart3:
        render_pie("Appointment Status", counts_frame(appointments["status"], "status"), "status")

    st.subheader("Resource Snapshot")
    resource_chart = px.bar(resources, x="resource", y=["available", "total"], barmode="group")
    st.plotly_chart(resource_chart, use_container_width=True)

elif section == "Disease":
    st.subheader("Disease Prediction")
    upload_col, disease_col = st.columns([1, 1])
    with upload_col:
        uploaded_report = st.file_uploader("Drag and drop patient symptoms file", type=["txt", "csv"])
        uploaded_text = ""
        if uploaded_report is not None:
            uploaded_text = uploaded_report.getvalue().decode("utf-8", errors="ignore")
            st.text_area("Uploaded symptoms preview", uploaded_text[:1200], height=140)
    disease_options = sorted(diseases["possible_condition"].unique().tolist())
    with disease_col:
        selected_diseases = st.multiselect(
            "Types of diseases",
            disease_options,
            default=disease_options[:2],
        )
        typed_symptoms = st.text_area("Or type symptoms", "chest pain, cough, high fever", height=140)

    disease_view = diseases[diseases["possible_condition"].isin(selected_diseases)] if selected_diseases else diseases
    st.subheader("Related Disease Matter")
    st.dataframe(disease_view, use_container_width=True, hide_index=True)
    dc1, dc2 = st.columns(2)
    with dc1:
        render_pie("Disease Type Mix", counts_frame(disease_view["possible_condition"], "condition"), "condition")
    with dc2:
        render_pie("Urgency Mix", counts_frame(disease_view["urgency"], "urgency"), "urgency")

    matched_rows = diseases[
        diseases["symptom"].apply(lambda symptom: symptom.lower() in (uploaded_text + " " + typed_symptoms).lower())
    ]
    if not matched_rows.empty:
        st.success("Matched from symptoms:")
        st.dataframe(matched_rows, use_container_width=True, hide_index=True)

    st.subheader("Diabetes Risk Calculator")
    c1, c2, c3, c4 = st.columns(4)
    pregnancies = c1.number_input("Pregnancies", min_value=0, max_value=15, value=1)
    glucose = c2.number_input("Glucose", min_value=50, max_value=260, value=118)
    blood_pressure = c3.number_input("Blood Pressure", min_value=40, max_value=220, value=78)
    skin_thickness = c4.number_input("Skin Thickness", min_value=0, max_value=80, value=24)
    c5, c6, c7, c8 = st.columns(4)
    insulin = c5.number_input("Insulin", min_value=0, max_value=500, value=85)
    bmi = c6.number_input("BMI", min_value=12.0, max_value=60.0, value=27.4, step=0.1)
    pedigree = c7.number_input("Diabetes Pedigree", min_value=0.0, max_value=3.0, value=0.43, step=0.01)
    age = c8.number_input("Age", min_value=1, max_value=110, value=36)

    score, label, reasons = diabetes_risk_score(
        pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age
    )
    st.progress(score / 100, text=f"{label} risk - {score}%")
    st.write("Main indicators:", ", ".join(reasons))
    st.caption("This demo prediction is decision-support only and is not a medical diagnosis.")
    risk_chart = pd.DataFrame({"segment": ["Risk", "Remaining"], "value": [score, 100 - score]})
    render_pie("Prediction Pie", risk_chart, "segment", "value")

    st.subheader("Symptom Knowledge Base")
    st.dataframe(diseases, use_container_width=True, hide_index=True)
    render_pie(
        "Disease Dataset Mix",
        counts_frame(diseases["possible_condition"], "condition"),
        "condition",
    )

elif section == "Appointments":
    st.subheader("Appointment Booking Form")
    with st.form("appointment_form", clear_on_submit=True):
        col1, col2, col3 = st.columns(3)
        patient = col1.text_input("Patient", "New Patient")
        phone = col1.text_input("Phone number", "+91")
        doctor = col2.selectbox("Doctor", doctors["name"])
        appt_date = col3.date_input("Date", date.today() + timedelta(days=1))
        col4, col5, col6 = st.columns(3)
        appt_time = col4.time_input("Time", datetime.strptime("10:00", "%H:%M").time())
        visit_type = col5.selectbox("Type", ["Consultation", "Follow-up", "Emergency Review", "Lab Review"])
        status = col6.selectbox("Status", ["Confirmed", "Pending"])
        reason = st.text_area("Reason / symptoms", "Routine consultation")
        submitted = st.form_submit_button("Book / Preview Appointment", type="primary")
    if submitted:
        new_appointment = pd.DataFrame(
            [
                {
                    "appointment_id": f"A-{301 + len(st.session_state.appointments_df)}",
                    "patient": patient,
                    "doctor": doctor,
                    "date": appt_date,
                    "time": appt_time.strftime("%H:%M"),
                    "type": visit_type,
                    "status": status,
                    "phone": phone,
                    "reason": reason,
                }
            ]
        )
        st.session_state.appointments_df = pd.concat(
            [st.session_state.appointments_df, new_appointment],
            ignore_index=True,
        )
        appointments = st.session_state.appointments_df
        st.success(
            f"Appointment added: {patient} ({phone}) with {doctor} on {appt_date} at {appt_time.strftime('%H:%M')} - {status}."
        )

    c1, c2 = st.columns(2)
    with c1:
        render_pie("Appointment Status", counts_frame(appointments["status"], "status"), "status")
    with c2:
        render_pie("Visit Type Mix", counts_frame(appointments["type"], "type"), "type")
    st.dataframe(appointments, use_container_width=True, hide_index=True)

elif section == "Emergency":
    st.subheader("Emergency Response")
    c1, c2, c3 = st.columns(3)
    emergency_patient = c1.selectbox("Patient", patients["name"], key="emergency_patient")
    emergency_type = c2.selectbox(
        "Emergency type",
        ["Chest pain", "Stroke signs", "Breathing difficulty", "Accident trauma", "Severe bleeding"],
    )
    ambulance_required = c3.toggle("Ambulance required", value=True)
    pulse = c1.slider("Emergency pulse", 40, 180, 126)
    spo2 = c2.slider("Emergency SpO2", 60, 100, 89)
    systolic_bp = c3.slider("Emergency BP", 70, 230, 182)
    priority, action = triage(emergency_type, pulse, spo2, 99.0, systolic_bp)
    available_emergency_doctors = doctors[
        (doctors["specialty"].isin(["Emergency", "Cardiology", "General Medicine"])) | (doctors["availability"] == "Available")
    ]
    st.error(f"{priority}: {action}")
    st.write(
        "Assigned team:",
        ", ".join(f"{row.name} ({row.specialty})" for row in available_emergency_doctors.head(3).itertuples()),
    )
    st.write("Ambulance:", "Dispatch now" if ambulance_required else "Standby")
    emergency_chart = pd.DataFrame({"item": ["Pulse", "SpO2", "BP"], "value": [pulse, spo2, systolic_bp]})
    render_pie("Emergency Vitals Pie", emergency_chart, "item", "value")
    if st.button("Create Emergency Alert", type="primary"):
        alert = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "patient": emergency_patient,
            "type": emergency_type,
            "priority": priority,
            "pulse": pulse,
            "spo2": spo2,
            "bp": systolic_bp,
            "ambulance": "Yes" if ambulance_required else "No",
        }
        st.session_state.emergency_alerts.append(alert)
        st.success(f"Emergency alert created for {emergency_patient}: {emergency_type}. Team notified.")
    if st.session_state.emergency_alerts:
        st.subheader("Created Emergency Alerts")
        st.dataframe(pd.DataFrame(st.session_state.emergency_alerts), use_container_width=True, hide_index=True)

elif section == "Resources":
    st.subheader("Hospital Resource Allocation")
    edited = st.data_editor(resources, use_container_width=True, hide_index=True, disabled=["status"])
    critical = edited[edited["status"] == "Critical"]
    if not critical.empty:
        st.error("Critical stock: " + ", ".join(critical["resource"].tolist()))
    else:
        st.success("All resources are above critical level.")

    fig = px.bar(edited, x="resource", y="available", color="status", text="available")
    st.plotly_chart(fig, use_container_width=True)
    render_pie("Resource Status Pie", counts_frame(edited["status"], "status"), "status")

elif section == "Notify":
    st.subheader("SMS / WhatsApp Notifications")
    selected_patient = st.selectbox("Patient", patients["name"], key="notify_patient")
    patient_row = patients[patients["name"] == selected_patient].iloc[0]
    phone_number = st.text_input("Phone number with country code", "+91")
    channel = st.radio("Channel", ["SMS", "WhatsApp"], horizontal=True)
    message = st.text_area("Message", patient_summary(patient_row), height=130)
    send_text = st.text_input("Type SEND to confirm")
    encoded_message = quote(message)
    clean_phone = phone_number.replace("+", "").replace(" ", "").replace("-", "")
    with st.expander("Twilio credentials", expanded=True):
        c1, c2 = st.columns(2)
        ui_account_sid = c1.text_input("Account SID", value=os.getenv("TWILIO_ACCOUNT_SID", ""), type="password")
        ui_auth_token = c2.text_input("Auth Token", value=os.getenv("TWILIO_AUTH_TOKEN", ""), type="password")
        c3, c4 = st.columns(2)
        ui_sms_from = c3.text_input("SMS From", value=os.getenv("TWILIO_SMS_FROM", ""), placeholder="+1234567890")
        ui_whatsapp_from = c4.text_input(
            "WhatsApp From",
            value=os.getenv("TWILIO_WHATSAPP_FROM", ""),
            placeholder="whatsapp:+14155238886",
        )
    action_col, fallback_col = st.columns(2)
    with action_col:
        if st.button("Send Notification", type="primary", use_container_width=True):
            if send_text.strip().upper() != "SEND":
                st.error("Type SEND to confirm before sending the notification.")
            else:
                ok, result = send_patient_notification(
                    phone_number,
                    message,
                    channel,
                    ui_account_sid,
                    ui_auth_token,
                    ui_sms_from,
                    ui_whatsapp_from,
                )
                if ok:
                    st.success(result)
                else:
                    st.warning(result)
    with fallback_col:
        if channel == "WhatsApp":
            st.link_button("Open WhatsApp Fallback", f"https://wa.me/{clean_phone}?text={encoded_message}", use_container_width=True)
        else:
            st.link_button("Open SMS Fallback", f"sms:{phone_number}?body={encoded_message}", use_container_width=True)

    st.subheader("Quick Send High Risk Patients")
    high_risk_message = "High risk patients today: " + "; ".join(patient_summary(row) for _, row in high_risk_patients.iterrows())
    st.text_area("High risk summary", high_risk_message, height=110)
    n1, n2 = st.columns(2)
    with n1:
        render_pie("Patient Risk For Messages", counts_frame(patients["risk"], "risk"), "risk")
    with n2:
        render_pie("Patient Status For Messages", counts_frame(patients["status"], "status"), "status")

elif section == "Assistant":
    st.subheader("Healthcare Assistant")
    question = st.chat_input("Ask about symptoms, resources, doctors, or appointments")
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hi, I can help with hospital operations and basic symptom guidance."}
        ]

    if question:
        q = question.lower()
        if "bed" in q or "resource" in q:
            answer = "Current available resources: " + ", ".join(
                f"{row.resource}: {row.available}/{row.total}" for row in resources.itertuples()
            )
        elif "doctor" in q:
            available = doctors[doctors["availability"] == "Available"]
            answer = "Available doctors: " + ", ".join(f"{r.name} ({r.specialty})" for r in available.itertuples())
        elif "appointment" in q:
            answer = f"There are {len(appointments)} appointments in the schedule. Use the Appointments tab to preview a new booking."
        elif "fever" in q or "cough" in q:
            answer = "For fever/cough, monitor temperature, hydrate, and seek care urgently if breathing difficulty or SpO2 below 94%."
        elif "chest" in q:
            answer = "Chest pain should be treated as urgent. Move to emergency evaluation and run ECG/vitals immediately."
        else:
            answer = "I can answer about beds, doctors, appointments, triage, fever, cough, and chest pain."
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer})

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    render_pie("Assistant Topics", pd.DataFrame({"topic": ["Beds", "Doctors", "Appointments", "Symptoms"], "count": [1, 1, 1, 2]}), "topic")

elif section == "Reports":
    st.subheader("Reports and Analytics")
    risk_report = patients.groupby(["condition", "risk"]).size().reset_index(name="patients")
    st.plotly_chart(px.bar(risk_report, x="condition", y="patients", color="risk"), use_container_width=True)
    r1, r2 = st.columns(2)
    with r1:
        render_pie("Condition Mix", counts_frame(patients["condition"], "condition"), "condition")
    with r2:
        render_pie("Resource Status Mix", counts_frame(resources["status"], "status"), "status")

    st.download_button(
        "Download Patient Report CSV",
        patients.to_csv(index=False),
        file_name="patient_report.csv",
        mime="text/csv",
        type="primary",
    )
    st.download_button(
        "Download Resource Report CSV",
        resources.to_csv(index=False),
        file_name="resource_report.csv",
        mime="text/csv",
    )
