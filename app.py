import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import os
import google.generativeai as genai

# -------------------------------
# 🔐 Configure Gemini 2.5 Flash
# -------------------------------
genai.configure(api_key="AIzaSyArQ4siQbdLssYHP1n0LPsXenOWPyfvXAg")
chat_model = genai.GenerativeModel("gemini-2.5-flash")

# -------------------------------
# 🧠 Load Model and Scaler
# -------------------------------
model = joblib.load("notebooks/random_forest_model.pkl")
scaler = joblib.load("notebooks/scaler.pkl")
# -------------------------------
# 🚀 Main Navigation
# -------------------------------
st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Go to", ["Heart Risk Prediction", "Health Tips", "User History", "Gemini Chat"])

# -------------------------------
# 👤 User Identification
# -------------------------------
st.markdown("## 👤 User Identification")
user_id = st.text_input("Enter your Name or ID")

if not user_id:
    st.warning("Please enter your name or ID to proceed.")
    st.stop()

# -------------------------------
# 🮢 Heart Attack Risk UI
# -------------------------------
if page == "Heart Risk Prediction":
    st.title("❤️ Heart Attack Risk Prediction")
    st.write("Enter your health details to predict your heart attack risk.")

    age = st.slider("Age", 1, 100, 50)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 400, 200)
    triglycerides = st.number_input("Triglycerides (mg/dL)", 50, 1000, 150)
    heart_rate = st.number_input("Resting Heart Rate (bpm)", 40, 200, 70)
    systolic = st.number_input("Systolic BP (mmHg)", 90, 200, 120)
    diastolic = st.number_input("Diastolic BP (mmHg)", 60, 140, 80)

    diabetes = st.selectbox("Diabetes", ["No", "Yes"])
    family_history = st.selectbox("Family History of Heart Disease", ["No", "Yes"])
    smoking = st.selectbox("Smoking", ["No", "Yes"])
    obesity = st.selectbox("Obesity", ["No", "Yes"])
    alcohol = st.selectbox("Alcohol Consumption", ["No", "Yes"])
    previous_heart_problems = st.selectbox("Previous Heart Problems", ["No", "Yes"])
    medication_use = st.selectbox("Medication Use", ["No", "Yes"])

    exercise = st.slider("Exercise Hours Per Week", 0.0, 20.0, 3.0)
    stress_level = st.slider("Stress Level (0=Low, 10=High)", 0, 10, 5)
    sedentary_hours = st.slider("Sedentary Hours Per Day", 0.0, 16.0, 6.0)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    sleep_hours = st.slider("Sleep Hours Per Day", 0.0, 12.0, 7.0)

    sex_binary = 1 if sex == "Male" else 0
    diabetes = 1 if diabetes == "Yes" else 0
    family_history = 1 if family_history == "Yes" else 0
    smoking = 1 if smoking == "Yes" else 0
    obesity = 1 if obesity == "Yes" else 0
    alcohol = 1 if alcohol == "Yes" else 0
    previous_heart_problems = 1 if previous_heart_problems == "Yes" else 0
    medication_use = 1 if medication_use == "Yes" else 0

    input_data = pd.DataFrame([{ 
        "Age": age,
        "Triglycerides": triglycerides,
        "Sex": sex_binary,
        "Cholesterol": cholesterol,
        "Heart Rate": heart_rate,
        "Diabetes": diabetes,
        "Family History": family_history,
        "Smoking": smoking,
        "Obesity": obesity,
        "Alcohol Consumption": alcohol,
        "Exercise Hours Per Week": exercise,
        "Previous Heart Problems": previous_heart_problems,
        "Medication Use": medication_use,
        "Stress Level": stress_level,
        "Sedentary Hours Per Day": sedentary_hours,
        "BMI": bmi,
        "Sleep Hours Per Day": sleep_hours,
        "Systolic": systolic,
        "Diastolic": diastolic
    }])

    percentage = None
    risk_label = None

    if st.button("Predict Heart Attack Risk"):
        input_scaled = scaler.transform(input_data)
        prob = model.predict_proba(input_scaled)[0][1]
        percentage = round(prob * 100, 2)

        if prob < 0.4:
            risk_label = "Low"
            st.success(f"✅ Low Risk of Heart Attack ({percentage}%)")
        elif prob < 0.7:
            risk_label = "Moderate"
            st.warning(f"🟡 Moderate Risk of Heart Attack ({percentage}%)")
        else:
            risk_label = "High"
            st.error(f"🔴 High Risk of Heart Attack ({percentage}%)")

        record = input_data.copy()
        record["Risk (%)"] = percentage
        record["Risk Level"] = risk_label
        record["User"] = user_id
        record["Date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        history_file = "user_history.csv"
        if os.path.exists(history_file):
            history_df = pd.read_csv(history_file)
            updated_df = pd.concat([history_df, record], ignore_index=True)
        else:
            updated_df = record

        updated_df.to_csv(history_file, index=False)

# -------------------------------
# 📊 User History
# -------------------------------
elif page == "User History":
    st.title("📊 Your Health History")
    history_file = "user_history.csv"
    if os.path.exists(history_file):
        history_df = pd.read_csv(history_file)
        user_data = history_df[history_df["User"] == user_id]
        if not user_data.empty:
            st.dataframe(user_data.sort_values("Date", ascending=False))
        else:
            st.info("No past records found for this user.")
    else:
        st.info("No history file found.")

# -------------------------------
# 🌾 Health Tips - Slide Navigation
# -------------------------------
elif page == "Health Tips":
    st.title("❤️ General Heart Health & Wellness Guide")

    tip_sections = [
        "Nutrition", "Physical Fitness", "Stress Management", "Sleep & Rest", "Habits to Avoid", "Yoga & Meditation", "Videos & Resources"
    ]

    if "tip_index" not in st.session_state:
        st.session_state.tip_index = 0

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Previous"):
            st.session_state.tip_index = (st.session_state.tip_index - 1) % len(tip_sections)
    with col2:
        if st.button("Next ➡️"):
            st.session_state.tip_index = (st.session_state.tip_index + 1) % len(tip_sections)

    current_tip = tip_sections[st.session_state.tip_index]
    st.subheader(current_tip)

    if current_tip == "Nutrition":
        # st.image("https://cdn.pixabay.com/photo/2016/07/21/11/17/salad-1538901_960_720.jpg", use_container_width=True)
        st.markdown("""
        - Eat more fruits and vegetables, whole grains, and healthy fats.
        - Include nuts, seeds, olive oil, and fiber-rich foods.
        - Avoid sugary drinks, red meats, and excessive salt.
        """)

    elif current_tip == "Physical Fitness":
        # st.image("https://i.pinimg.com/736x/b5/9f/b6/b59fb61f9775765ca5f11e15b9d820a7.jpg",use_container_width=True)
        st.markdown("""
        - Get at least 150 minutes of moderate activity each week.
        - Include walking, cycling, or swimming in your routine.
        - Take breaks during long sitting periods.
        """)

    elif current_tip == "Stress Management":
        # st.image("https://cdn.pixabay.com/photo/2017/01/20/00/30/yoga-1994667_960_720.jpg", use_container_width=True)
        st.markdown("""
        - Practice mindfulness, yoga, or breathing exercises.
        - Maintain a good work-life balance.
        - Get sunlight and spend time in nature.
        """)

    elif current_tip == "Sleep & Rest":
        st.markdown("""
        - Aim for 7–9 hours of sleep daily.
        - Avoid screens before bed and maintain a consistent sleep schedule.
        """)

    elif current_tip == "Habits to Avoid":
        st.markdown("""
        - Don’t smoke or use tobacco.
        - Limit alcohol and processed foods.
        - Reduce caffeine and manage anger constructively.
        """)

    elif current_tip == "Yoga & Meditation":
        # st.image("https://cdn.pixabay.com/photo/2017/08/02/01/01/yoga-2562210_1280.jpg", use_container_width=True)
        # st.image("https://cdn.pixabay.com/photo/2016/11/29/04/01/yoga-1868634_1280.jpg", use_container_width=True)
        # st.image("https://cdn.pixabay.com/photo/2018/01/10/21/04/yoga-3074519_1280.jpg", use_container_width=True)
        st.markdown("""
        - Try yoga poses like **Viparita Karani (Legs-Up-the-Wall Pose)** and **Setu Bandhasana (Bridge Pose)**.
        - Practice **Anulom Vilom** and **Bhramari Pranayama** daily for heart rhythm and blood pressure.
        - Meditate 10–20 minutes a day to calm the nervous system.
        - Use guided meditations or mindfulness apps.
        - Follow heart-specific yoga sequences.
        - Combine yoga and breathing with nature exposure when possible.
        """)
        st.markdown("**Helpful Yoga & Meditation Links:**")
        st.markdown("- [Yoga for Heart Health by Yoga With Adriene](https://www.youtube.com/watch?v=H5T8dVvxCwE)")
        st.markdown("- [Meditation for Heart Health](https://www.youtube.com/watch?v=inpok4MKVLM)")
        st.markdown("- [Yoga Poses for a Healthy Heart | Cure.fit](https://www.youtube.com/watch?v=EEJy3T0zAhQ)")

    elif current_tip == "Videos & Resources":
        st.video("https://www.youtube.com/watch?v=_Zem0_qsDg0")
        st.markdown("- [Mayo Clinic: Heart-Healthy Living](https://www.mayoclinic.org/diseases-conditions/heart-disease/in-depth/heart-healthy-living/art-20045957)")
        st.markdown("- [American Heart Association](https://www.heart.org/)")

# -------------------------------
# 🧠 Gemini Chat
# -------------------------------
elif page == "Gemini Chat":
    st.title("💬 Gemini Heart Risk Assistant")

    if "gemini_chat" not in st.session_state:
        st.session_state.gemini_chat = chat_model.start_chat()
        st.session_state.risk_context_sent = False

    chat_input = st.text_input("Ask Gemini a question related to your heart risk prediction:")

    if chat_input:
        with st.spinner("Gemini is thinking..."):
            try:
                if not st.session_state.risk_context_sent:
                    history_file = "user_history.csv"
                    if os.path.exists(history_file):
                        history_df = pd.read_csv(history_file)
                        user_data = history_df[history_df["User"] == user_id]
                        if not user_data.empty:
                            latest = user_data.sort_values("Date", ascending=False).iloc[0]
                            context_msg = (
                                f"The user's most recent heart attack risk prediction was categorized as **{latest['Risk Level']}** "
                                f"with a predicted probability of **{latest['Risk (%)']}%**. "
                                f"Please respond with suggestions tailored to this risk level."
                            )
                            st.session_state.gemini_chat.send_message(context_msg)
                        else:
                            st.session_state.gemini_chat.send_message(
                                "The user has not received a heart attack prediction yet. Please answer with general heart health advice."
                            )
                    st.session_state.risk_context_sent = True

                response = st.session_state.gemini_chat.send_message(chat_input)
                st.markdown(f"**You:** {chat_input}")
                st.markdown(f"**Gemini:** {response.text}")

            except Exception as e:
                st.error(f"Gemini error: {e}")
