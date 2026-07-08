"""
Squat Movement Tracker
This project will be used to track the movement of a squat movement.
We will use the mediapipe library to track the movement of the body.
In this project, the monitored leg is only the left leg.
"""

from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmark,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "mediapipe" / "pose_landmarker_heavy.task"
VISIBILITY_THRESHOLD = 0.5


def create_pose_landmarker() -> PoseLandmarker:
    """Create a PoseLandmarker configured for webcam video frames."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Pose model not found at {MODEL_PATH}. "
            "Download pose_landmarker_heavy.task into models/mediapipe/."
        )

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options)


def is_landmark_visible(landmark, threshold: float = VISIBILITY_THRESHOLD) -> bool:
    """Return True when a landmark is visible enough for angle math."""
    if landmark.visibility is None:
        return True
    return landmark.visibility > threshold


# state machine definitions
class SquatFormTracker:
    """
    State machine for the squat movement analysis.
    """
    def __init__(self):
        self.CURRENT_STATE = "STAND"
        self.REP_COUNTER = 0
        
        # angle thresholds
        self.DEEP_THRESHOLD = 100.0
        self.STAND_THRESHOLD = 160.0
    
    def calculate_knee_angle(self, hip, knee, ankle):
        """calculate the 2D interior angle at the knee joint using vectors """
        a = np.array([hip.x, hip.y])
        b = np.array([knee.x, knee.y])
        c = np.array([ankle.x, ankle.y])
        
        vector_ba = a - b
        vector_bc = c - b
        
        # calculate the dot product of the two vectors
        dot_product = np.dot(vector_ba, vector_bc)
        
        # calculate the magnitude of the two vectors
        magnitude_ba = np.linalg.norm(vector_ba)
        magnitude_bc = np.linalg.norm(vector_bc)
        
        cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        # calculate the angle in radians
        angle_radians = np.arccos(cosine_angle)
        return np.degrees(angle_radians)

    def update_state_machine(self, knee_angle):
        """Processes the state transitions based on the live joint angle."""
        if self.CURRENT_STATE == "STAND":
            if knee_angle <= self.STAND_THRESHOLD:
                self.CURRENT_STATE = "DESCEND"
                print("DESCEND")
            else:
                self.CURRENT_STATE = "STAND"
                print("STAND")
                
        elif self.CURRENT_STATE == "DESCEND":
            if knee_angle <= self.DEEP_THRESHOLD:
                self.CURRENT_STATE = "DEEP"
                print("DEEP")
            elif knee_angle > self.STAND_THRESHOLD:
                self.CURRENT_STATE = "STAND"
                print("Cancelled DESCEND, state reset to STAND")
                
        elif self.CURRENT_STATE == "DEEP":
            if knee_angle > self.STAND_THRESHOLD:
                self.CURRENT_STATE = "STAND"
                self.REP_COUNTER += 1
                print(f"Rep completed, counter: {self.REP_COUNTER}")
            else:
                self.CURRENT_STATE = "DEEP"
                print("DEEP")
                
        return self.REP_COUNTER, self.CURRENT_STATE

    def render_overlay(self, frame, hip, knee, ankle, angle):
        """converts coordinates to pixel values and draws the visual UI overlay."""
        h, w, _ = frame.shape
        
        px_hip = (int(hip.x * w), int(hip.y * h))
        px_knee = (int(knee.x * w), int(knee.y * h))
        px_ankle = (int(ankle.x * w), int(ankle.y * h))
        
        # dynamic color selection based on state
        color = (255, 255, 255) # default to white
        
        if self.CURRENT_STATE == "STAND":
            color = (0, 255, 0) # green
        elif self.CURRENT_STATE == "DESCEND":
            color = (0, 165, 255) # orange
        elif self.CURRENT_STATE == "DEEP":
            color = (255, 0, 0) # blue
        
        # draw the bones (lines)
        cv2.line(frame, px_hip, px_knee, color, 3, cv2.LINE_AA)
        cv2.line(frame, px_knee, px_ankle, color, 3, cv2.LINE_AA)
        
        # draw joints (circles)
        cv2.circle(frame, px_hip, 5, (0, 0, 255), -1)
        cv2.circle(frame, px_knee, 5, (0, 0, 255), -1)
        cv2.circle(frame, px_ankle, 5, (0, 0, 255), -1)
        
        # draw the angle text beside the knee joint
        cv2.putText(frame, f"Angle: {angle:.1f} deg", (px_knee[0] + 10, px_knee[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        
        # draw dashboard background panel
        cv2.rectangle(frame, (10, 10), (250, 100), (0, 0, 0), -1)
        
        # print metrics onto dashboard panel
        cv2.putText(frame, f"State: {self.CURRENT_STATE}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Rep Counter: {self.REP_COUNTER}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

def main():
    """main function to run the squat movement tracker."""    
    # initialize the video capture
    cap = cv2.VideoCapture(0)
    
    # initialize the state machine
    form_tracker = SquatFormTracker()
    frame_timestamp_ms = 0

    print("Starting squat movement tracker... press 'q' to quit.")

    with create_pose_landmarker() as landmarker:
        while cap.isOpened():
            # read the frame from the video capture
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from video capture.")
                break
            
            # convert the frame BGR to RGB for MediaPipe Tasks API
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = Image(
                image_format=ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame),
            )
            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 33
            
            # extract and process the pose landmarks
            if not results.pose_landmarks:
                cv2.putText(frame, "No pose landmarks detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
            else:
                pose_landmarks = results.pose_landmarks[0]
                
                # get the hip, knee, and ankle landmarks
                hip = pose_landmarks[PoseLandmark.LEFT_HIP]
                knee = pose_landmarks[PoseLandmark.LEFT_KNEE]
                ankle = pose_landmarks[PoseLandmark.LEFT_ANKLE]
                
                # ensure the landmarks are visible enough for angle math
                if not all(
                    is_landmark_visible(landmark)
                    for landmark in (hip, knee, ankle)
                ):
                    cv2.putText(frame, "Landmarks are not visible", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                else:
                    knee_angle = form_tracker.calculate_knee_angle(hip, knee, ankle)
                    form_tracker.update_state_machine(knee_angle)
                    form_tracker.render_overlay(frame, hip, knee, ankle, knee_angle)

            # display the frame
            cv2.imshow("Squat Movement Tracker", frame)
            
            # wait for 1ms and check for 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    # release the video capture and close the window
    cap.release()
    cv2.destroyAllWindows()
    print("Exiting squat movement tracker.")

if __name__ == "__main__":
    main()
