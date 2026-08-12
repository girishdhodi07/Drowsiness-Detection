import cv2
import mediapipe as mp
import math
import time
try:
    import pygame
    pygame.mixer.init()
    # Replace 'alarm.wav' with your custom audio file path if available
    ALARM_SOUND_AVAILABLE = False  
except ImportError:
    ALARM_SOUND_AVAILABLE = False

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,  # Enables precise eye/iris landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark Indices for Left and Right Eyes
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # [p1, p2, p3, p4, p5, p6]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # [p1, p2, p3, p4, p5, p6]

# Thresholds
EAR_THRESHOLD = 0.21        # EAR below this value indicates closed eyes
CLOSED_TIME_THRESHOLD = 1.5 # Time in seconds before alarm triggers

def calculate_distance(point1, point2):
    """Calculates Euclidean distance between two 2D points."""
    return math.hypot(point1.x - point2.x, point1.y - point2.y)

def calculate_ear(landmarks, eye_indices):
    """
    Computes Eye Aspect Ratio (EAR) using 6 landmark points.
    p1, p4: Horizontal corners
    p2, p6: Top/bottom vertical pair 1
    p3, p5: Top/bottom vertical pair 2
    """
    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]

    # Vertical distances
    v1 = calculate_distance(p2, p6)
    v2 = calculate_distance(p3, p5)
    
    # Horizontal distance
    h = calculate_distance(p1, p4)

    ear = (v1 + v2) / (2.0 * h)
    return ear

def trigger_alarm():
    """Generates an audible alarm."""
    # Play system beep sound as default fallback
    try:
        import winsound
        winsound.Beep(2500, 500) # Frequency: 2500Hz, Duration: 500ms
    except ImportError:
        print("\a", end="", flush=True) # Terminal bell fallback for Mac/Linux

# Webcam capture
cap = cv2.VideoCapture(0)

sleep_start_time = None
drowsy_alert = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Calculate EAR for both eyes
            left_ear = calculate_ear(landmarks, LEFT_EYE)
            right_ear = calculate_ear(landmarks, RIGHT_EYE)
            avg_ear = (left_ear + right_ear) / 2.0

            # Draw Eye Contours
            for idx in LEFT_EYE + RIGHT_EYE:
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Check if eyes are closed
            if avg_ear < EAR_THRESHOLD:
                if sleep_start_time is None:
                    sleep_start_time = time.time()
                
                closed_duration = time.time() - sleep_start_time

                # Trigger Alarm if closed longer than threshold
                if closed_duration >= CLOSED_TIME_THRESHOLD:
                    drowsy_alert = True
                    trigger_alarm()
            else:
                sleep_start_time = None
                drowsy_alert = False

            # On-Screen Visual Feedback
            status_color = (0, 255, 0) if avg_ear >= EAR_THRESHOLD else (0, 165, 255)
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            if drowsy_alert:
                # Flash RED warning banner
                cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 255), -1)
                cv2.putText(frame, "DROWSINESS ALERT! WAKE UP!", (50, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    cv2.imshow("Drowsiness Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()