import cv2
import mediapipe as mp
import threading
import json
import time
from flask import Flask, jsonify
from flask_cors import CORS

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

latest_hand = None
lock = threading.Lock()

def hand_tracking_loop():
    global latest_hand
    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        hand_data = []

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            h, w, _ = frame.shape

            for idx, lm in enumerate(hand_landmarks.landmark):
                hand_data.append({
                    "id": idx,
                    "x_norm": float(lm.x),
                    "y_norm": float(lm.y),
                    "z_norm": float(lm.z)
                })

        with lock:
            latest_hand = hand_data

app = Flask(__name__)
CORS(app)

@app.route("/hand", methods=["GET"])
def get_hand():
    global latest_hand
    with lock:
        data = latest_hand
    if data is None:
        return jsonify({"hand": []})
    return jsonify({"hand": data})

def run_flask():
    app.run(host="0.0.0.0", port=5005, debug=False, use_reloader=False)

if __name__ == "__main__":
    t = threading.Thread(target=hand_tracking_loop, daemon=True)
    t.start()
    run_flask()
    cap.release()
    cv2.destroyAllWindows()