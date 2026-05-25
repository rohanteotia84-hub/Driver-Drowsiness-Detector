import cv2
import os
import sys
import time
import base64
import threading
import urllib.request
import numpy as np
from flask import Flask, render_template, Response
from flask_socketio import SocketIO, emit

# Initialize Flask and SocketIO
app = Flask(__name__, template_folder='templates')
app.config['SECRET_KEY'] = 'drowsy_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize Pygame Mixer for Alert Sound
try:
    from pygame import mixer
    mixer.init()
    sound_available = True
    sound = mixer.Sound('alarm.wav')
except Exception as e:
    print(f"[WARNING] Pygame mixer initialization failed: {e}. Audio alerts disabled.")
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

TASK_MODEL_PATH = 'face_landmarker.task'

# Global Application State
class AppState:
    def __init__(self):
        self.camera_active = False
        self.tracking_mode = "Mediapipe" if (has_mediapipe and not has_tf) else "CNN"
        self.score_threshold = 15
        self.ear_threshold = 0.22
        self.is_muted = False
        self.current_score = 0
        self.eye_state = "Not Found"
        self.alert_active = False
        
        # Session Stats
        self.session_start_time = None
        self.drowsy_event_count = 0
        self.was_drowsy_last_frame = False
        
        # Thread safety
        self.lock = threading.Lock()
        self.latest_frame = None
        
        # Load models
        self.model = None
        self.face_cascade = None
        self.leye_cascade = None
        self.reye_cascade = None
        self.detector = None
        
        self.init_models()

    def init_models(self):
        # Init CNN Haar Cascades and Keras model
        if has_tf and os.path.exists('models/cnnCat2.h5'):
            try:
                self.model = load_model('models/cnnCat2.h5')
                self.face_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_frontalface_alt.xml'))
                self.leye_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_lefteye_2splits.xml'))
                self.reye_cascade = cv2.CascadeClassifier(os.path.join('haar cascade files', 'haarcascade_righteye_2splits.xml'))
                print("[INFO] Web Backend loaded CNN model successfully.")
            except Exception as e:
                print(f"[ERROR] Web Backend failed to load CNN model: {e}")
                
        # Init Mediapipe Face Landmarker
        if has_mediapipe:
            # Download task model if it is missing
            if not os.path.exists(TASK_MODEL_PATH):
                print("[INFO] Downloading face_landmarker.task model (5.6 MB)...")
                url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
                try:
                    urllib.request.urlretrieve(url, TASK_MODEL_PATH)
                    print("[INFO] Download completed.")
                except Exception as e:
                    print(f"[ERROR] Failed to download face landmarker model: {e}")
                    return

            try:
                base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1
                )
                self.detector = vision.FaceLandmarker.create_from_options(options)
                
                # Eye landmarks indices
                self.LEFT_EYE_LANDMARKS = [33, 133, 160, 144, 158, 153]
                self.RIGHT_EYE_LANDMARKS = [362, 263, 385, 380, 387, 373]
                print("[INFO] Web Backend initialized Mediapipe Face Landmarker.")
            except Exception as e:
                print(f"[ERROR] Web Backend failed to load Mediapipe Face Landmarker: {e}")

    def calculate_ear(self, landmarks, eye_indices, img_w, img_h):
        points = []
        for idx in eye_indices:
            lm = landmarks[idx]
            points.append((lm.x * img_w, lm.y * img_h))
        h_dist = np.linalg.norm(np.array(points[0]) - np.array(points[1]))
        v_dist1 = np.linalg.norm(np.array(points[2]) - np.array(points[3]))
        v_dist2 = np.linalg.norm(np.array(points[4]) - np.array(points[5]))
        return (v_dist1 + v_dist2) / (2.0 * h_dist)

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        eye_state = "Not Found"
        ear_val = None
        
        if self.tracking_mode == "CNN" and self.model is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
            left_eye_rects = self.leye_cascade.detectMultiScale(gray)
            right_eye_rects = self.reye_cascade.detectMultiScale(gray)
            
            rpred = [99]
            lpred = [99]
            
            for (x, y, w_f, h_f) in faces:
                cv2.rectangle(frame, (x, y), (x+w_f, y+h_f), (255, 255, 255), 1)
                
            for (x, y, w_e, h_e) in right_eye_rects:
                r_eye = frame[y:y+h_e, x:x+w_e]
                r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
                r_eye = cv2.resize(r_eye, (24, 24)) / 255.0
                r_eye = np.expand_dims(r_eye.reshape(24, 24, -1), axis=0)
                rpred = np.argmax(self.model.predict(r_eye, verbose=0), axis=-1)
                cv2.rectangle(frame, (x, y), (x+w_e, y+h_e), (0, 255, 0) if rpred[0] == 1 else (0, 0, 255), 1)
                break
                
            for (x, y, w_e, h_e) in left_eye_rects:
                l_eye = frame[y:y+h_e, x:x+w_e]
                l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
                l_eye = cv2.resize(l_eye, (24, 24)) / 255.0
                l_eye = np.expand_dims(l_eye.reshape(24, 24, -1), axis=0)
                lpred = np.argmax(self.model.predict(l_eye, verbose=0), axis=-1)
                cv2.rectangle(frame, (x, y), (x+w_e, y+h_e), (0, 255, 0) if lpred[0] == 1 else (0, 0, 255), 1)
                break
                
            if rpred[0] == 0 and lpred[0] == 0:
                eye_state = "Closed"
                self.current_score += 1
            elif rpred[0] == 1 or lpred[0] == 1:
                eye_state = "Open"
                self.current_score -= 1
            else:
                eye_state = "Not Found"
                self.current_score -= 1
                
        elif self.tracking_mode == "Mediapipe" and self.detector is not None:
            # Convert BGR frame to RGB for Mediapipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            
            results = self.detector.detect(mp_image)
            if results.face_landmarks:
                landmarks = results.face_landmarks[0]
                l_ear = self.calculate_ear(landmarks, self.LEFT_EYE_LANDMARKS, w, h)
                r_ear = self.calculate_ear(landmarks, self.RIGHT_EYE_LANDMARKS, w, h)
                ear_val = (l_ear + r_ear) / 2.0
                
                if ear_val < self.ear_threshold:
                    eye_state = "Closed"
                    self.current_score += 1
                else:
                    eye_state = "Open"
                    self.current_score -= 1
                    
                # Draw eye landmarks on frame
                for idx in self.LEFT_EYE_LANDMARKS + self.RIGHT_EYE_LANDMARKS:
                    lm = landmarks[idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 255), -1)
            else:
                eye_state = "Not Found"
                self.current_score -= 1
                
        else:
            eye_state = "Error"
            self.current_score -= 1
            
        self.current_score = max(self.current_score, 0)
        self.eye_state = eye_state
        
        # Check alarm conditions
        if self.current_score > self.score_threshold:
            self.alert_active = True
            if not self.was_drowsy_last_frame:
                self.drowsy_event_count += 1
                self.was_drowsy_last_frame = True
                
            if sound_available and not self.is_muted:
                try:
                    if not mixer.get_busy():
                        sound.play()
                except Exception:
                    pass
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
            cv2.putText(frame, "DROWSY WARNING", (w // 2 - 140, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        else:
            self.alert_active = False
            if self.current_score < (self.score_threshold // 2):
                self.was_drowsy_last_frame = False
                
        # Draw HUD on image
        cv2.rectangle(frame, (10, 10), (220, 95), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, f"State: {self.eye_state}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Score: {self.current_score}/{self.score_threshold}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if ear_val is not None:
            cv2.putText(frame, f"EAR: {ear_val:.2f}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, f"Mode: {self.tracking_mode}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return frame

state = AppState()

def webcam_thread():
    global state
    cap = None
    
    while True:
        with state.lock:
            active = state.camera_active
            
        if active:
            if cap is None:
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    print("[ERROR] Failed to open webcam.")
                    with state.lock:
                        state.camera_active = False
                    cap = None
                    socketio.emit('log', {'msg': 'Error: Failed to open webcam. Check device connection.'})
                    continue
                else:
                    with state.lock:
                        state.session_start_time = time.time()
                    socketio.emit('log', {'msg': 'Webcam started. Processing stream...'})
            
            ret, frame = cap.read()
            if not ret:
                socketio.emit('log', {'msg': 'Error: Failed to read frame from camera.'})
                time.sleep(0.1)
                continue
                
            # Process the frame
            with state.lock:
                processed_frame = state.process_frame(frame)
                state.latest_frame = processed_frame
                
            # Send status update via SocketIO
            elapsed_time = 0
            with state.lock:
                if state.session_start_time:
                    elapsed_time = int(time.time() - state.session_start_time)
                metrics = {
                    'score': state.current_score,
                    'eye_state': state.eye_state,
                    'alert_active': state.alert_active,
                    'drowsy_count': state.drowsy_event_count,
                    'elapsed_time': elapsed_time
                }
            socketio.emit('metrics', metrics)
            
            # Control frame rate
            time.sleep(0.03)
            
        else:
            if cap is not None:
                cap.release()
                cap = None
                with state.lock:
                    state.latest_frame = None
                    state.current_score = 0
                    state.eye_state = "Not Found"
                    state.alert_active = False
                    state.session_start_time = None
                socketio.emit('log', {'msg': 'Webcam stopped.'})
            time.sleep(0.1)

# Start background webcam thread
threading.Thread(target=webcam_thread, daemon=True).start()

# Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

def generate_video_stream():
    global state
    while True:
        with state.lock:
            frame = state.latest_frame
            
        if frame is not None:
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Camera Stopped. Toggle Start above.", (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            ret, buffer = cv2.imencode('.jpg', placeholder)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04)

@app.route('/video_feed')
def video_feed():
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

# SocketIO Event Handlers
@socketio.on('connect')
def handle_connect():
    print(f"[SOCKETIO] Client connected.")
    with state.lock:
        config = {
            'camera_active': state.camera_active,
            'tracking_mode': state.tracking_mode,
            'score_threshold': state.score_threshold,
            'ear_threshold': state.ear_threshold,
            'is_muted': state.is_muted,
            'has_tf': has_tf,
            'has_mediapipe': has_mediapipe
        }
    emit('config', config)
    emit('log', {'msg': f'Connected to server. Modes available: CNN={has_tf}, Mediapipe={has_mediapipe}'})

@socketio.on('toggle_camera')
def handle_toggle_camera(data):
    global state
    with state.lock:
        state.camera_active = data['active']
        action = "starting" if state.camera_active else "stopping"
    socketio.emit('log', {'msg': f'Webcam is {action}...'})
    socketio.emit('status_change', {'camera_active': state.camera_active})

@socketio.on('change_mode')
def handle_change_mode(data):
    global state
    mode = data['mode']
    if mode == "CNN" and (not has_tf or not os.path.exists('models/cnnCat2.h5')):
        emit('log', {'msg': 'Error: CNN mode unavailable (TensorFlow missing or model file not found).'})
        return
    if mode == "Mediapipe" and not has_mediapipe:
        emit('log', {'msg': 'Error: Mediapipe mode unavailable (Mediapipe library not found).'})
        return
        
    with state.lock:
        state.tracking_mode = mode
    socketio.emit('log', {'msg': f'Switched tracking mode to: {mode}'})
    socketio.emit('status_change', {'tracking_mode': state.tracking_mode})

@socketio.on('update_settings')
def handle_update_settings(data):
    global state
    with state.lock:
        state.score_threshold = int(data.get('score_threshold', state.score_threshold))
        state.ear_threshold = float(data.get('ear_threshold', state.ear_threshold))
        state.is_muted = bool(data.get('is_muted', state.is_muted))
        
    socketio.emit('log', {'msg': f'Settings updated (Threshold={state.score_threshold}, EAR={state.ear_threshold:.2f}, Mute={state.is_muted})'})
    socketio.emit('status_change', {
        'score_threshold': state.score_threshold,
        'ear_threshold': state.ear_threshold,
        'is_muted': state.is_muted
    })

@socketio.on('reset_stats')
def handle_reset_stats():
    global state
    with state.lock:
        state.drowsy_event_count = 0
        if state.camera_active:
            state.session_start_time = time.time()
    socketio.emit('log', {'msg': 'Session stats reset.'})

if __name__ == '__main__':
    print("[INFO] Starting Driver Drowsiness Dashboard server...")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
