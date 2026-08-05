import cv2
import mediapipe as mp
import numpy as np
import pickle
import warnings

warnings.filterwarnings('ignore')

# Load trained model
with open('model/model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

print("--- Real-Time Sign Language Recognition Active ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # 1. Gather raw x, y, z coordinates
            raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

            # 2. Normalize relative to wrist (Landmark 0) exactly like collect_data.py
            wrist = raw_coords[0]
            normalized_coords = raw_coords - wrist
            features = normalized_coords.flatten().reshape(1, -1)

            # 3. Predict gesture
            try:
                prediction = model.predict(features)
                predicted_character = str(prediction[0])

                # Draw prediction box
                cv2.rectangle(frame, (20, 20), (450, 90), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"Sign: {predicted_character}",
                    (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3,
                    cv2.LINE_AA
                )
            except Exception as e:
                print(f"Prediction Error: {e}")

    cv2.imshow("AI Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()