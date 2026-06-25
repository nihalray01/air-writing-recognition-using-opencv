import cv2
import numpy as np
from hand_tracker import HandTracker
from recognizer import predict_digit

tracker = HandTracker()

cap = cv2.VideoCapture(0)

canvas = None

prev_x = 0
prev_y = 0

draw_color = (255, 0, 255)

brush_thickness = 15
eraser_thickness = 30

tool_name = "PURPLE"

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    img, landmarks = tracker.findHands(img)

    # =========================
    # BUTTONS
    # =========================

    cv2.rectangle(img, (0, 0), (100, 70), (255, 0, 0), -1)
    cv2.rectangle(img, (100, 0), (200, 70), (0, 255, 0), -1)
    cv2.rectangle(img, (200, 0), (300, 70), (0, 0, 255), -1)
    cv2.rectangle(img, (300, 0), (400, 70), (0, 0, 0), -1)
    cv2.rectangle(img, (400, 0), (500, 70), (150, 150, 150), -1)

    cv2.putText(img, "Blue", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.putText(img, "Green", (110, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.putText(img, "Red", (225, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.putText(img, "Erase", (310, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.putText(img, "Clear", (410, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    # =========================
    # HAND DETECTION
    # =========================

    if landmarks:

        fingers = tracker.fingersUp()
        print(fingers)

        x = landmarks[8][1]
        y = landmarks[8][2]

        cv2.circle(img, (x, y), 10, (0, 255, 0), -1)

        # =========================
        # SELECTION MODE
        # INDEX + MIDDLE FINGER
        # =========================

        if fingers == [0, 1, 1, 0, 0]:

            prev_x = 0
            prev_y = 0

            if y < 70:

                if 0 < x < 100:
                    draw_color = (255, 0, 0)
                    tool_name = "BLUE"

                elif 100 < x < 200:
                    draw_color = (0, 255, 0)
                    tool_name = "GREEN"

                elif 200 < x < 300:
                    draw_color = (0, 0, 255)
                    tool_name = "RED"

                elif 300 < x < 400:
                    draw_color = (0, 0, 0)
                    tool_name = "ERASER"

                elif 400 < x < 500:
                    canvas = np.zeros_like(canvas)
                    tool_name = "CLEAR"
                    print("Canvas Cleared")

        # =========================
        # DRAW MODE
        # ONLY INDEX FINGER
        # =========================

        elif fingers == [0, 1, 0, 0, 0]:

            if prev_x == 0 and prev_y == 0:
                prev_x = x
                prev_y = y

            if draw_color == (0, 0, 0):

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    (0, 0, 0),
                    eraser_thickness
                )

            else:

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    draw_color,
                    brush_thickness
                )

            prev_x = x
            prev_y = y

        # =========================
        # OPEN PALM OR OTHER GESTURE
        # =========================

        else:

            prev_x = 0
            prev_y = 0

    else:

        prev_x = 0
        prev_y = 0

    # =========================
    # MERGE CANVAS
    # =========================

    img = cv2.addWeighted(img, 0.7, canvas, 0.3, 0)

    # =========================
    # SHOW CURRENT TOOL
    # =========================

    cv2.putText(
        img,
        f"Tool: {tool_name}",
        (10, 470),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("Air Writing Project", img)

    key = cv2.waitKey(1)

    # CLEAR

    if key == ord('c'):
        canvas = np.zeros_like(canvas)
        print("Canvas Cleared")

    # SAVE

    if key == ord('s'):
        cv2.imwrite("drawing.png", canvas)
        print("Drawing Saved Successfully")

    # AI PREDICTION

    if key == ord('p'):

        digit, confidence = predict_digit(canvas)

        print(f"Prediction: {digit}")
        print(f"Confidence: {confidence:.2f}")

    # EXIT

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()