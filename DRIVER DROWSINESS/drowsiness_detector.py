import cv2
import os
import sys
import numpy as np
import time
import urllib.request

# Initialize Pygame Mixer for Alert Sound
try:
    from pygame import mixer
    mixer.init()
    sound_available = True
    sound = mixer.Sound('alarm.wav')
except Exception as e:
    print(f"[WARNING] Pygame mixer initialization failed: {e}. Audio alerts will be disabled.")
    sound_available = False

# Try importing TensorFlow/Keras for CNN mode
has_tf = False
try:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    from tensorflow.keras.models import load_model
    has_tf = True
except ImportError:
    pass

# Try importing Mediapipe for Face Mesh mode
has_mediapipe = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    has_mediapipe = True
except ImportError:
    pass

# Check if we can run at least one mode
if not has_tf and not has_mediapipe:
    print("\n[CRITICAL ERROR] Neither TensorFlow nor Mediapipe is installed.")
    print("Please install the dependencies by running: pip install -r requirements.txt\n")
    sys.exit(1)

# Configuration Parameters
CNN_MODEL_PATH = 'models/cnnCat2.h5'
TASK_MODEL_PATH = 'face_landmarker.task'
ALARM_SCORE_THRESHOLD = 15     # Score at which alarm sounds
EAR_THRESHOLD = 0.22           # EAR value below which eye is considered closed (Mediapipe mode)

class DrowsinessDetector:
    def __init__(self, use_cnn=True):
        self.score = 0
        self.thicc = 2
        self.alarm_playing = False
        
        # Determine tracking mode
        if use_cnn and has_tf and os.path.exists(CNN_MODEL_PATH):
            self.mode = "CNN"
            print("[INFO] Initializing Drowsiness Detector in CNN mode (OpenCV + Keras)...")
            self.face_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_frontalface_alt.xml'))
            self.leye_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_lefteye_2splits.xml'))
            self.reye_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_righteye_2splits.xml'))
            
            try:
                self.model = load_model(CNN_MODEL_PATH)
                print("[INFO] Successfully loaded CNN model.")
            except Exception as e:
                print(f"[ERROR] Failed to load CNN model from '{CNN_MODEL_PATH}': {e}")
                if has_mediapipe:
                    print("[INFO] Falling back to Mediapipe Face Mesh mode...")
                    self.init_mediapipe()
                else:
                    sys.exit(1)
        else:
            if use_cnn:
                if not has_tf:
                    print("[INFO] TensorFlow/Keras not found. Falling back to Mediapipe mode...")
                elif not os.path.exists(CNN_MODEL_PATH):
                    print(f"[INFO] CNN Model '{CNN_MODEL_PATH}' not found. Falling back to Mediapipe mode...")
            
            if has_mediapipe:
                self.init_mediapipe()
            else:
                print("[CRITICAL] Requested CNN mode, but TensorFlow is missing and Mediapipe is not installed.")
                sys.exit(1)

    def init_mediapipe(self):
        self.mode = "Mediapipe"
        print("[INFO] Initializing Drowsiness Detector in Mediapipe Face Landmarker mode...")
        
        # Download task model if it is missing
        if not os.path.exists(TASK_MODEL_PATH):
            print("[INFO] Downloading face_landmarker.task model (5.6 MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            try:
                urllib.request.urlretrieve(url, TASK_MODEL_PATH)
                print("[INFO] Download completed.")
            except Exception as e:
                print(f"[CRITICAL ERROR] Failed to download face landmarker model: {e}")
                sys.exit(1)
                
        # Initialize Mediapipe Face Landmarker
        try:
            base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)
            
            # Mediapipe eye landmark indices
            # Left eye: horizontal (33, 133), vertical pairs (160, 144) and (158, 153)
            self.LEFT_EYE_LANDMARKS = [33, 133, 160, 144, 158, 153]
            # Right eye: horizontal (362, 263), vertical pairs (385, 380) and (387, 373)
            self.RIGHT_EYE_LANDMARKS = [362, 263, 385, 380, 387, 373]
        except Exception as e:
            print(f"[CRITICAL ERROR] Failed to initialize Mediapipe Face Landmarker: {e}")
            sys.exit(1)

    def calculate_ear(self, landmarks, eye_indices, img_w, img_h):
        """
        Calculates Eye Aspect Ratio (EAR) based on landmarks coordinates.
        """
        points = []
        for idx in eye_indices:
            lm = landmarks[idx]
            points.append((lm.x * img_w, lm.y * img_h))
        
        # points mapping:
        # 0: horiz_1, 1: horiz_2, 2: vert_1_top, 3: vert_1_bot, 4: vert_2_top, 5: vert_2_bot
        h_dist = np.linalg.norm(np.array(points[0]) - np.array(points[1]))
        v_dist1 = np.linalg.norm(np.array(points[2]) - np.array(points[3]))
        v_dist2 = np.linalg.norm(np.array(points[4]) - np.array(points[5]))
        
        ear = (v_dist1 + v_dist2) / (2.0 * h_dist)
        return ear

    def process_frame_cnn(self, frame):
        """
        Processes frame using OpenCV Haar Cascades and CNN classification.
        """
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
        left_eye_rects = self.leye_cascade.detectMultiScale(gray)
        right_eye_rects = self.reye_cascade.detectMultiScale(gray)
        
        rpred = [99] # 99 means not detected / unknown
        lpred = [99]
        
        # Draw face rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 1)
            
        # Process right eyes
        for (x, y, w, h) in right_eye_rects:
            r_eye = frame[y:y+h, x:x+w]
            r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
            r_eye = cv2.resize(r_eye, (24, 24))
            r_eye = r_eye / 255.0
            r_eye = r_eye.reshape(24, 24, -1)
            r_eye = np.expand_dims(r_eye, axis=0)
            
            preds = self.model.predict(r_eye, verbose=0)
            rpred = np.argmax(preds, axis=-1)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0) if rpred[0] == 1 else (0, 0, 255), 1)
            break
            
        # Process left eyes
        for (x, y, w, h) in left_eye_rects:
            l_eye = frame[y:y+h, x:x+w]
            l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
            l_eye = cv2.resize(l_eye, (24, 24))
            l_eye = l_eye / 255.0
            l_eye = l_eye.reshape(24, 24, -1)
            l_eye = np.expand_dims(l_eye, axis=0)
            
            preds = self.model.predict(l_eye, verbose=0)
            lpred = np.argmax(preds, axis=-1)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0) if lpred[0] == 1 else (0, 0, 255), 1)
            break
            
        # Update score logic
        if rpred[0] == 0 and lpred[0] == 0:
            eye_state = "Closed"
            self.score += 1
        elif rpred[0] == 1 or lpred[0] == 1:
            eye_state = "Open"
            self.score -= 1
        else:
            eye_state = "Not Found"
            self.score -= 1
            
        self.score = max(self.score, 0)
        return eye_state, self.score

    def process_frame_mediapipe(self, frame):
        """
        Processes frame using Mediapipe Face Landmarker and EAR.
        """
        height, width = frame.shape[:2]
        
        # Convert OpenCV frame (BGR) to Mediapipe Image (RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        results = self.detector.detect(mp_image)
        eye_state = "Not Found"
        
        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            
            # Calculate EAR for both eyes
            l_ear = self.calculate_ear(landmarks, self.LEFT_EYE_LANDMARKS, width, height)
            r_ear = self.calculate_ear(landmarks, self.RIGHT_EYE_LANDMARKS, width, height)
            
            avg_ear = (l_ear + r_ear) / 2.0
            
            # Check if eyes are closed based on threshold
            if avg_ear < EAR_THRESHOLD:
                eye_state = "Closed"
                self.score += 1
            else:
                eye_state = "Open"
                self.score -= 1
            
            # Draw eye landmarks
            for idx in self.LEFT_EYE_LANDMARKS + self.RIGHT_EYE_LANDMARKS:
                lm = landmarks[idx]
                x, y = int(lm.x * width), int(lm.y * height)
                cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)
                
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if avg_ear >= EAR_THRESHOLD else (0, 0, 255), 2)
        else:
            self.score -= 1
            
        self.score = max(self.score, 0)
        return eye_state, self.score

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[CRITICAL] Webcam could not be opened. Check connection.")
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        print("\nPress 'q' to quit the application.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            height, width = frame.shape[:2]
            
            # Process frame based on selected mode
            if self.mode == "CNN":
                eye_state, score = self.process_frame_cnn(frame)
            else:
                eye_state, score = self.process_frame_mediapipe(frame)
                
            # Draw HUD
            cv2.rectangle(frame, (0, height - 50), (280, height), (0, 0, 0), thickness=cv2.FILLED)
            
            status_color = (255, 255, 255)
            if eye_state == "Closed":
                status_color = (0, 0, 255)
            elif eye_state == "Open":
                status_color = (0, 255, 0)
                
            cv2.putText(frame, f"Eyes: {eye_state}", (10, height - 20), font, 0.6, status_color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Score: {score}", (160, height - 20), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Mode: {self.mode}", (30, 40), font, 0.7, (255, 165, 0), 2, cv2.LINE_AA)
            
            if score > ALARM_SCORE_THRESHOLD:
                cv2.putText(frame, "DROWSY ALERT!", (width // 2 - 120, height // 2 - 20), font, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
                if sound_available:
                    try:
                        if not mixer.get_busy():
                            sound.play()
                    except Exception:
                        pass
                
                self.thicc = min(self.thicc + 2, 16) if (int(time.time() * 5) % 2 == 0) else max(self.thicc - 2, 2)
                cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), self.thicc)
            else:
                self.thicc = 2
                
            cv2.imshow('Driver Drowsiness Detector', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        if sound_available:
            mixer.quit()

if __name__ == '__main__':
    detector = DrowsinessDetector(use_cnn=True)
    detector.run()
