import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

names = {ord("1"): "palm", ord("2"): "fist", ord("3"): "point", ord("4"): "peace"}
counts = {"palm": 0, "fist": 0, "point": 0, "peace": 0}

file_exists = os.path.exists("gestures.csv")
f = open("gestures.csv", "a", newline="")
writer = csv.writer(f)

if not file_exists:
    header = ["label"]
    for i in range(21):
        header.append("x" + str(i))
        header.append("y" + str(i))
    writer.writerow(header)


def normalize(hand):
    wx = hand.landmark[0].x
    wy = hand.landmark[0].y
    row = []
    for p in hand.landmark:
        row.append(p.x - wx)
        row.append(p.y - wy)
    biggest = max(abs(v) for v in row)
    if biggest == 0:
        return None
    return [v / biggest for v in row]


recording = None
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        print("camera not working")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        if recording is not None:
            row = normalize(hand)
            if row is not None:
                writer.writerow([recording] + row)
                counts[recording] += 1

    if recording is None:
        status = "NOT recording - press 1 2 3 4"
        color = (0, 0, 255)
    else:
        status = "RECORDING " + recording + ": " + str(counts[recording])
        color = (0, 255, 0)

    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, "1 palm  2 fist  3 point  4 peace  space stop  q quit", (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        recording = None
    elif key in names:
        recording = names[key]

f.close()
cap.release()
cv2.destroyAllWindows()
print(counts)