import cv2
import mediapipe as mp
import csv
import os
import numpy as np

import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

# Initialize MediaPipe Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

CSV_FILE = 'hand_landmarks_data.csv'

# Create CSV file with headers if it doesn't exist
if not os.path.exists(CSV_FILE):
    headers = ['label']
    for i in range(21):
        headers.extend([f'x_{i}', f'y_{i}', f'z_{i}'])

    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

print("--- Hand Landmark Collector ---")
print("1. Show hand gesture to webcam.")
print("2. Press 's' to start saving 100 frames.")
print("3. Press 'q' to exit.")

cap = cv2.VideoCapture(0)

current_label = None
collecting = False
sample_count = 0
TARGET_SAMPLES = 100

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not access webcam.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    status = "Press 's' to collect gesture" if not collecting else f"Collecting '{current_label}': {sample_count}/{TARGET_SAMPLES}"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            if collecting:
                raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                
                # Normalize relative to wrist (landmark 0)
                wrist = raw_coords[0]
                normalized_coords = raw_coords - wrist
                flattened_row = [current_label] + normalized_coords.flatten().tolist()

                with open(CSV_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(flattened_row)

                sample_count += 1
                if sample_count >= TARGET_SAMPLES:
                    collecting = False
                    print(f"Finished saving {TARGET_SAMPLES} samples for '{current_label}'!")

    color = (0, 255, 0) if not collecting else (0, 0, 255)
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("Sign Data Collector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') and not collecting:
        current_label = input("Enter label name (e.g. hello, A, thumbs_up): ").strip()
        if current_label:
            sample_count = 0
            collecting = True
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()