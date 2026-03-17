import cv2
import mediapipe as mp
import pyautogui
import math
import time

# --- настройки ---
SMOOTHING = 10          # сглаживание движения курсора
SPEED_MULT = 1.2        # ускорение движения курсора
CLICK_DIST = 0.045      # порог щепотки (большой + палец)
FIST_THRESHOLD = 0.08   # порог "кулака" (для фильтра)
CLICK_COOLDOWN = 0.18   # защита от дребезга кликов (сек)

# --- камера ---
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,   # две руки
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

screen_w, screen_h = pyautogui.size()

# сглаженный курсор
cursor_x, cursor_y = screen_w // 2, screen_h // 2

# состояния drag
left_drag = False        # drag ЛКМ (безымянный+большой ЛЕВОЙ руки)
right_drag = False       # drag ПКМ (мизинец+большой ЛЕВОЙ руки)

last_l_click_time = 0
last_r_click_time = 0


def dist(a, b):
    return math.dist(a, b)


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_handedness and result.multi_hand_landmarks:
        for hand_label, hand_landmarks in zip(result.multi_handedness,
                                              result.multi_hand_landmarks):

            label = hand_label.classification[0].label  # 'Left' или 'Right'

            wrist = hand_landmarks.landmark[0]
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            ring_tip = hand_landmarks.landmark[16]
            pinky_tip = hand_landmarks.landmark[20]

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # расстояния
            d_thumb_index = dist((thumb_tip.x, thumb_tip.y), (index_tip.x, index_tip.y))
            d_thumb_middle = dist((thumb_tip.x, thumb_tip.y), (middle_tip.x, middle_tip.y))
            d_thumb_ring = dist((thumb_tip.x, thumb_tip.y), (ring_tip.x, ring_tip.y))
            d_thumb_pinky = dist((thumb_tip.x, thumb_tip.y), (pinky_tip.x, pinky_tip.y))

            d_wrist_index = dist((wrist.x, wrist.y), (index_tip.x, index_tip.y))
            d_wrist_middle = dist((wrist.x, wrist.y), (middle_tip.x, middle_tip.y))
            d_wrist_ring = dist((wrist.x, wrist.y), (ring_tip.x, ring_tip.y))
            d_wrist_pinky = dist((wrist.x, wrist.y), (pinky_tip.x, pinky_tip.y))

            avg_finger_dist = (d_wrist_index + d_wrist_middle +
                               d_wrist_ring + d_wrist_pinky) / 4.0

            fist = avg_finger_dist < FIST_THRESHOLD
            now = time.time()

            # --- ПРАВАЯ РУКА: движение курсора ---
            if label == 'Right':
                ix, iy = index_tip.x, index_tip.y  # 0..1

                target_x = ix * screen_w
                target_y = iy * screen_h

                cursor_x = cursor_x + (target_x - cursor_x) / SMOOTHING * SPEED_MULT
                cursor_y = cursor_y + (target_y - cursor_y) / SMOOTHING * SPEED_MULT

                pyautogui.moveTo(cursor_x, cursor_y)

                cx, cy = int(ix * w), int(iy * h)
                cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
                cv2.putText(frame, "RIGHT (MOVE)", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # --- ЛЕВАЯ РУКА: жесты ---
            if label == 'Left':
                cv2.putText(frame, "LEFT (GESTURES)", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                if avg_finger_dist > FIST_THRESHOLD * 0.7:

                    # 1) ЛКМ клик (указательный + большой)
                    if d_thumb_index < CLICK_DIST and not fist:
                        if now - last_l_click_time > CLICK_COOLDOWN and not left_drag and not right_drag:
                            pyautogui.click(button='left')
                            last_l_click_time = now
                            cv2.putText(frame, "L-CLICK", (10, 120),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    # 2) ПКМ клик (средний + большой)
                    if d_thumb_middle < CLICK_DIST and not fist:
                        if now - last_r_click_time > CLICK_COOLDOWN and not left_drag and not right_drag:
                            pyautogui.click(button='right')
                            last_r_click_time = now
                            cv2.putText(frame, "R-CLICK", (10, 160),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                    # 3) ЛКМ drag (безымянный + большой)
                    if d_thumb_ring < CLICK_DIST and not fist:
                        if not left_drag and not right_drag:
                            pyautogui.mouseDown(button='left')
                            left_drag = True
                        cv2.putText(frame, "RING L-DRAG", (10, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    else:
                        if left_drag and d_thumb_ring >= CLICK_DIST:
                            pyautogui.mouseUp(button='left')
                            left_drag = False

                    # 4) ПКМ drag (мизинец + большой)
                    if d_thumb_pinky < CLICK_DIST and not fist:
                        if not right_drag and not left_drag:
                            pyautogui.mouseDown(button='right')
                            right_drag = True
                        cv2.putText(frame, "PINKY R-DRAG", (10, 240),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
                    else:
                        if right_drag and d_thumb_pinky >= CLICK_DIST:
                            pyautogui.mouseUp(button='right')
                            right_drag = False

    cv2.imshow("Hand Mouse 2 Hands (Smooth+Fast)", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()