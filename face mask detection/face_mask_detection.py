
# 😷 REAL-TIME FACE MASK DETECTION USING AI (Python)

import cv2
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator



# STEP 1: BUILD CNN MODEL

def build_model():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# STEP 2: TRAIN MODEL

def train_model():
    print("📁 Loading dataset and training model...")

    train_data = ImageDataGenerator(rescale=1./255)
    train_generator = train_data.flow_from_directory(
        'dataset',
        target_size=(100,100),
        batch_size=8,
        class_mode='binary'
    )

    model = build_model()
    model.fit(train_generator, epochs=5)
    model.save('mask_detector_model.h5')
    print("✅ Model trained and saved as 'mask_detector_model.h5'")
    return model


# STEP 3: DETECT MASK IN REAL TIME

def start_detection():
    try:
        model = load_model('mask_detector_model.h5')
        print("✅ Loaded trained model.")
    except:
        model = train_model()

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)
    print("🎥 Starting webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (100, 100))
            normalized = face_resized / 255.0
            reshaped = np.reshape(normalized, (1,100,100,3))
            result = model.predict(reshaped)

            label = "Mask" if result < 0.5 else "No Mask"
            color = (0,255,0) if label == "Mask" else (0,0,255)

            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.imshow('Face Mask Detector', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# STEP 4: RUN PROJECT

if __name__ == "__main__":
    print("😷 FACE MASK DETECTION AI SYSTEM")
    print("--------------------------------")
    print("1. Train Model")
    print("2. Run Real-Time Detection")

    choice = input("Enter choice (1 or 2): ")

    if choice == '1':
        train_model()
    else:
        start_detection()
