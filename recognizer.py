import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.h5")

def predict_digit(canvas):

    gray = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        gray,
        (28,28)
    )

    resized = resized / 255.0

    resized = resized.reshape(
        1,
        28,
        28
    )

    prediction = model.predict(
        resized,
        verbose=0
    )

    digit = np.argmax(prediction)

    confidence = np.max(prediction)

    return digit, confidence