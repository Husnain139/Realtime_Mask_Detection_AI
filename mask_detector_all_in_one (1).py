import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -----------------------------
# Step 1: Load and Preprocess Dataset
# -----------------------------
def load_data(dataset_path, img_size=128):
    data = []
    labels = []
    for label, folder in enumerate(['with_mask', 'without_mask']):
        folder_path = os.path.join(dataset_path, folder)
        for file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file)
            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (img_size, img_size))
                data.append(img)
                labels.append(label)
            except:
                continue
    data = np.array(data) / 255.0
    labels = to_categorical(labels, 2)
    return train_test_split(data, labels, test_size=0.2)

# -----------------------------
# Step 2: Define CNN Model
# -----------------------------
def build_model(input_shape=(128, 128, 3)):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2,2),
        Dropout(0.25),
        
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Dropout(0.25),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# -----------------------------
# Step 3: Train and Save Model
# -----------------------------
def train_and_save_model():
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data('dataset')

    print("Building model...")
    model = build_model()

    print("Training model...")
    model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

    print("Saving model...")
    model.save("mask_detector_model.h5")
    print("Model saved as mask_detector_model.h5")
    
    
    
    
def list_available_cameras(max_devices=5):
    available_cameras = []
    print("Scanning for available cameras...")

    for i in range(max_devices):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)  # Use CAP_AVFOUNDATION for macOS
        if cap.isOpened():
            print(f"Camera {i} is available ✅")
            available_cameras.append(i)
            cap.release()
        else:
            print(f"Camera {i} not available ❌")

    return available_cameras
    

# -----------------------------
# Step 4: Real-time Detection
# -----------------------------
def real_time_detection():
    print("Loading trained model...")
    model = load_model("mask_detector_model.h5")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    print("Starting webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            try:
                face_input = cv2.resize(face, (128, 128)) / 255.0
                face_input = np.expand_dims(face_input, axis=0)

                prediction = model.predict(face_input)[0]
                label = "Mask" if np.argmax(prediction) == 0 else "No Mask"
                color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
                confidence = f"{np.max(prediction) * 100:.2f}%"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{label} {confidence}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            except:
                continue

        cv2.imshow("Real-Time Mask Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
# Main Program
# -----------------------------
if __name__ == "__main__":
    
    # available = list_available_cameras()

    # if not available:
    #     print("❌ No cameras found!")
    #     exit()

    # # Let user choose camera
    # print("Available Cameras:", available)
    # cam_index = int(input("Enter camera index to use: "))
    
    choice = input("Choose:\n1 - Train model\n2 - Real-time detection\nEnter: ")
    if choice == '1':
        train_and_save_model()
    elif choice == '2':
        real_time_detection()
    else:
        print("Invalid choice. Exiting.")
