import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import streamlit as st
import cv2
import numpy as np
import pickle
import time

import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

# --- Page Setup ---
st.set_page_config(page_title="Sign Language AI", layout="wide")
st.title("✌️ Smart Sign Language Recognition & Sentence Builder")
st.write("Hold a sign steadily for **1.5 seconds** to append it to your sentence.")

# --- Load Trained Model ---
@st.cache_resource
def load_model():
    try:
        with open('model/model.p', 'rb') as f:
            data = pickle.load(f)
            return data['model'], data.get('features', 126)
    except Exception as e:
        return None, 126

model, expected_features = load_model()

# --- Initialize Session State Variables ---
if "sentence" not in st.session_state:
    st.session_state.sentence = ""
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_time" not in st.session_state:
    st.session_state.last_time = time.time()

# --- Layout Columns ---
col1, col2 = st.columns([2, 1])

with col2:
    st.header("Prediction & Controls")
    pred_placeholder = st.empty()
    conf_placeholder = st.empty()
    st.markdown("---")
    
    st.subheader("Formed Sentence")
    # Dynamic placeholder so text updates live without requiring page reruns
    sentence_placeholder = st.empty()
    sentence_placeholder.text_area("Live Text Output:", value=st.session_state.sentence, height=100, key="text_box")

    # Control Buttons
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    if btn_col1.button("➕ Space"):
        st.session_state.sentence += " "
        sentence_placeholder.text_area("Live Text Output:", value=st.session_state.sentence, height=100, key="space_click")

    if btn_col2.button("⌫ Backspace"):
        st.session_state.sentence = st.session_state.sentence[:-1]
        sentence_placeholder.text_area("Live Text Output:", value=st.session_state.sentence, height=100, key="back_click")

    if btn_col3.button("🗑️ Clear All"):
        st.session_state.sentence = ""
        sentence_placeholder.text_area("Live Text Output:", value=st.session_state.sentence, height=100, key="clear_click")

with col1:
    run_app = st.checkbox("Start Webcam", value=False)
    FRAME_WINDOW = st.image([])

# --- MediaPipe Hands Setup ---
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Real-Time Camera Loop ---
if run_app and model is not None:
    cap = cv2.VideoCapture(0)

    while cap.isOpened() and run_app:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        predicted_character = "No Hand Detected"
        confidence = 0.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    rgb_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

            data_aux = []

            for hand_landmarks in results.multi_hand_landmarks:
                raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                wrist = raw_coords[0]
                normalized_coords = raw_coords - wrist
                data_aux.extend(normalized_coords.flatten().tolist())

            while len(data_aux) < expected_features:
                data_aux.append(0.0)
            data_aux = data_aux[:expected_features]

            try:
                # 1. Prediction
                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = str(prediction[0])

                # 2. Confidence
                probabilities = model.predict_proba([np.asarray(data_aux)])
                confidence = float(np.max(probabilities) * 100)

                # 3. Hold timer logic (1.0 second threshold)
                current_time = time.time()
                if predicted_character == st.session_state.last_prediction:
                    if current_time - st.session_state.last_time >= 1.0:
                        st.session_state.sentence += predicted_character + " "
                        st.session_state.last_time = current_time
                        # Update text box dynamically in loop
                        sentence_placeholder.text_area("Live Text Output:", value=st.session_state.sentence, height=100, key=f"text_{time.time()}")
                else:
                    st.session_state.last_prediction = predicted_character
                    st.session_state.last_time = current_time

            except Exception as e:
                predicted_character = f"Error: {e}"

        # Update Live Web Displays
        FRAME_WINDOW.image(rgb_frame)
        pred_placeholder.metric(label="Predicted Sign", value=predicted_character)
        conf_placeholder.progress(int(confidence), text=f"Confidence: {confidence:.1f}%")

    cap.release()