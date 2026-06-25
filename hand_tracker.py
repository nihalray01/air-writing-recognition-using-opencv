import cv2
import mediapipe as mp

class HandTracker:

    def __init__(self):
        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.mpDraw = mp.solutions.drawing_utils

        self.lmList = []

    def findHands(self, img):

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = self.hands.process(rgb)

        self.lmList = []

        if result.multi_hand_landmarks:

            for hand in result.multi_hand_landmarks:

                h, w, c = img.shape

                for id, lm in enumerate(hand.landmark):

                    cx = int(lm.x * w)
                    cy = int(lm.y * h)

                    self.lmList.append([id, cx, cy])

                self.mpDraw.draw_landmarks(
                    img,
                    hand,
                    self.mpHands.HAND_CONNECTIONS
                )

        return img, self.lmList

    def fingersUp(self):

        fingers = []

        if len(self.lmList) == 0:
            return []

        # Thumb
        if self.lmList[4][1] > self.lmList[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Index, Middle, Ring, Pinky
        tips = [8, 12, 16, 20]

        for tip in tips:

            if self.lmList[tip][2] < self.lmList[tip - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers