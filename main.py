# Real-Time Digit Classification using Webcam
# Uses trained CNN model + OpenCV for live prediction

import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# load the saved model
model_path = os.path.join("saved_model", "mnist_cnn.keras")
if not os.path.exists(model_path):
    print("Error: Model file not found!")
    print("Please run the training notebook first.")
    exit()

print("Loading model...")
model = load_model(model_path)
print("Model loaded successfully!")

# start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # flip the frame so it acts like a mirror
    frame = cv2.flip(frame, 1)

    # define region of interest (ROI) where user will show the digit
    roi_top, roi_bottom = 100, 380
    roi_left, roi_right = 150, 430

    # draw rectangle for ROI
    cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)
    cv2.putText(frame, "Show digit here", (roi_left, roi_top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # extract the ROI
    roi = frame[roi_top:roi_bottom, roi_left:roi_right]

    # preprocess the ROI for prediction
    # step 1: convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # step 2: apply blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    # step 3: threshold to get white digit on black background
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # step 4: resize to 28x28
    resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)

    # step 5: normalize pixel values to 0-1
    normalized = resized.astype("float32") / 255.0

    # step 6: reshape for model input (batch_size, height, width, channels)
    input_img = normalized.reshape(1, 28, 28, 1)

    # make prediction
    prediction = model.predict(input_img, verbose=0)
    predicted_digit = np.argmax(prediction[0])
    confidence = prediction[0][predicted_digit] * 100  # convert to percentage

    # display prediction on frame
    cv2.putText(frame, f"Prediction: {predicted_digit}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # show the preprocessed image (small preview)
    preview = cv2.resize(thresh, (100, 100))
    preview_color = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    frame[10:110, frame.shape[1]-110:frame.shape[1]-10] = preview_color
    cv2.putText(frame, "Processed", (frame.shape[1]-110, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    # show title
    cv2.putText(frame, "Digit Classifier", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # display the frame
    cv2.imshow("Real-Time Digit Classifier", frame)

    # press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()
print("Application closed.")
