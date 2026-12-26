"""
Multimodal Driver Drowsiness and Distraction Management System (Step 3)
=======================================================================
Fuses 5 complementary modalities:
  1. Geometric EAR (Eye Aspect Ratio) -> Micro-Sleep & Blinking Dynamics
  2. Geometric MAR (Mouth Aspect Ratio) -> Yawning & Early Fatigue Detection
  3. 3D Head Pose Estimation (solvePnP) -> Nodding Off & Gaze Distraction
  4. Deep PyTorch CNN Classifier -> Facial Fatigue Probability (from Step 1)
  5. PyTorch Distraction Engine -> Mobile Phone in Hand / to Ear (from Step 2)

Outputs:
  - Granular Drowsiness States: Alert | Sluggish | Micro-Sleep (1.5-3.0s) | Prolonged Sleep
  - Granular Distraction States: Focused | Looking Away | Phone in Hand | Phone to Ear
  - Unified Driver Risk Index (DRI: 0 - 100%)
"""

from pathlib import Path
import time
import math
from typing import Dict, Any, List, Tuple

import cv2
import numpy as np
import torch

# MediaPipe Tasks API
import mediapipe as mp
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
from mediapipe.tasks.python import BaseOptions

# Import Step 1 & Step 2 Modules
from predict import DrowsinessPredictor
from distraction_detector import DistractionDetector

# Optimization for AMD Ryzen 7 5700U 8-Core CPU
try:
    torch.set_num_threads(8)
except Exception:
    pass


class MultimodalFusionEngine:
    def __init__(
        self,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.58,
        microsleep_min_duration: float = 1.5,   # NHTSA micro-sleep threshold (seconds)
        prolonged_sleep_duration: float = 3.0,  # Emergency hazard threshold (seconds)
        yawn_min_duration: float = 1.5,
        head_nod_pitch: float = 15.0,          # degrees
        head_yaw_distraction: float = 28.0,    # degrees
    ):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.microsleep_min_duration = microsleep_min_duration
        self.prolonged_sleep_duration = prolonged_sleep_duration
        self.yawn_min_duration = yawn_min_duration
        self.head_nod_pitch = head_nod_pitch
        self.head_yaw_distraction = head_yaw_distraction

        project_dir = Path(__file__).resolve().parent

        # 1. Initialize MediaPipe FaceLandmarker
        task_model_path = project_dir / "face_landmarker.task"
        if not task_model_path.is_file():
            raise FileNotFoundError(f"Missing MediaPipe model at {task_model_path}")

        print("[1/3] Loading MediaPipe FaceLandmarker (468 3D Landmarks)...")
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

        # 2. Initialize Step 1 Deep CNN Predictor
        print("[2/3] Loading Step 1 Deep CNN Drowsiness Model (89.5% accuracy)...")
        cnn_checkpoint = project_dir / "drowsiness_cnn_best.pth"
        self.cnn_predictor = DrowsinessPredictor(model_path=cnn_checkpoint)

        # 3. Initialize Step 2 Mobile Phone Distraction Detector
        print("[3/3] Loading Step 2 PyTorch Distraction Detector...")
        self.distraction_detector = DistractionDetector(phone_conf_threshold=0.35)

        # Temporal State Trackers
        self.eye_closed_start_time = None
        self.eye_closed_duration = 0.0
        self.yawn_start_time = None
        self.yawn_duration = 0.0
        self.gaze_away_start_time = None
        self.gaze_away_duration = 0.0

        # Generic 3D Facial Model Points for Head Pose Estimation (PnP)
        # Aligned to OpenCV camera coordinates (+X right, +Y down, +Z into screen)
        self.model_points_3d = np.array([
            (0.0, 0.0, 0.0),             # Nose tip (index 1)
            (0.0, 330.0, 65.0),          # Chin (index 152)
            (-225.0, -170.0, 135.0),     # Left eye outer corner (index 33)
            (225.0, -170.0, 135.0),      # Right eye outer corner (index 263)
            (-150.0, 150.0, 125.0),      # Left mouth corner (index 61)
            (150.0, 150.0, 125.0),       # Right mouth corner (index 291)
        ], dtype=np.float64)

        # Landmark Indices for EAR & MAR
        self.left_eye_indices = [33, 160, 158, 133, 153, 144]
        self.right_eye_indices = [362, 385, 387, 263, 373, 380]
        # Inner mouth indices for yawning
        self.mouth_indices = [13, 14, 78, 308, 81, 178, 311, 402]

        print("[+] MultimodalFusionEngine initialized and ready!")

    @staticmethod
    def _compute_ear(landmarks_2d: np.ndarray, indices: List[int]) -> float:
        """Computes Eye Aspect Ratio (EAR) given 6 landmark coordinates."""
        p1 = landmarks_2d[indices[0]]  # Corner 1
        p2 = landmarks_2d[indices[1]]  # Top 1
        p3 = landmarks_2d[indices[2]]  # Top 2
        p4 = landmarks_2d[indices[3]]  # Corner 2
        p5 = landmarks_2d[indices[4]]  # Bottom 2
        p6 = landmarks_2d[indices[5]]  # Bottom 1

        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        h = np.linalg.norm(p1 - p4)

        if h < 1e-5:
            return 0.3
        return float((v1 + v2) / (2.0 * h))

    @staticmethod
    def _compute_mar(landmarks_2d: np.ndarray, indices: List[int]) -> float:
        """Computes Mouth Aspect Ratio (MAR) to measure yawning opening."""
        p_top = landmarks_2d[indices[0]]      # 13
        p_bottom = landmarks_2d[indices[1]]   # 14
        p_left = landmarks_2d[indices[2]]     # 78
        p_right = landmarks_2d[indices[3]]    # 308
        p_tl = landmarks_2d[indices[4]]       # 81
        p_bl = landmarks_2d[indices[5]]       # 178
        p_tr = landmarks_2d[indices[6]]       # 311
        p_br = landmarks_2d[indices[7]]       # 402

        v1 = np.linalg.norm(p_top - p_bottom)
        v2 = np.linalg.norm(p_tl - p_bl)
        v3 = np.linalg.norm(p_tr - p_br)
        h = np.linalg.norm(p_left - p_right)

        if h < 1e-5:
            return 0.1
        return float((v1 + v2 + v3) / (2.0 * h))

    def _estimate_head_pose(
        self, landmarks_2d: np.ndarray, frame_w: int, frame_h: int
    ) -> Tuple[float, float, float]:
        """Solves PnP to compute 3D head orientation (Pitch, Yaw, Roll in degrees)."""
        pose_indices = [1, 152, 33, 263, 61, 291]
        image_points = landmarks_2d[pose_indices].astype(np.float64)

        focal_length = frame_w
        center = (frame_w / 2.0, frame_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rvec, _ = cv2.solvePnP(
            self.model_points_3d,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)

        # Decompose rotation matrix into Euler angles
        sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
        singular = sy < 1e-6

        if not singular:
            pitch = math.atan2(rmat[2, 1], rmat[2, 2])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = math.atan2(rmat[1, 0], rmat[0, 0])
        else:
            pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = 0.0

        # Convert to degrees
        pitch_deg = float(np.degrees(pitch))
        yaw_deg = float(np.degrees(yaw))
        roll_deg = float(np.degrees(roll))

        return pitch_deg, yaw_deg, roll_deg

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Processes a video frame across all 5 modalities and fuses them.
        """
        now = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        # 1. Step 2 Distraction Detection (Mobile Phone)
        distraction_res = self.distraction_detector.process_frame(frame_bgr)

        # 2. MediaPipe Landmark Extraction
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = self.landmarker.detect(mp_image)

        face_detected = len(detection_result.face_landmarks) > 0
        landmarks_2d = None
        face_crop = None

        ear = 0.30
        mar = 0.15
        pitch, yaw, roll = 0.0, 0.0, 0.0
        cnn_fatigue_prob = 0.0

        if face_detected:
            raw_landmarks = detection_result.face_landmarks[0]
            # Convert normalized (0-1) coordinates to pixel space
            landmarks_2d = np.array([
                [int(lm.x * w), int(lm.y * h)] for lm in raw_landmarks
            ])

            # Calculate EAR (Eye Aspect Ratio)
            left_ear = self._compute_ear(landmarks_2d, self.left_eye_indices)
            right_ear = self._compute_ear(landmarks_2d, self.right_eye_indices)
            ear = (left_ear + right_ear) / 2.0

            # Calculate MAR (Mouth Aspect Ratio)
            mar = self._compute_mar(landmarks_2d, self.mouth_indices)

            # Estimate Head Pose
            pitch, yaw, roll = self._estimate_head_pose(landmarks_2d, w, h)

            # Extract Face Bounding Box & Run Step 1 PyTorch CNN
            fx_min, fy_min = np.min(landmarks_2d, axis=0)
            fx_max, fy_max = np.max(landmarks_2d, axis=0)
            # Add padding
            pad_x = int((fx_max - fx_min) * 0.15)
            pad_y = int((fy_max - fy_min) * 0.15)
            x1 = max(0, fx_min - pad_x)
            y1 = max(0, fy_min - pad_y)
            x2 = min(w, fx_max + pad_x)
            y2 = min(h, fy_max + pad_y)

            if (x2 - x1) > 20 and (y2 - y1) > 20:
                face_crop = frame_bgr[y1:y2, x1:x2]
                cnn_res = self.cnn_predictor.predict(face_crop)
                cnn_fatigue_prob = cnn_res["fatigue_prob"]

        # 3. State Machine & Duration Evaluation
        # A. Eye Closure (Micro-Sleep / Sleep)
        eyes_closed = ear < self.ear_threshold
        if eyes_closed:
            if self.eye_closed_start_time is None:
                self.eye_closed_start_time = now
            self.eye_closed_duration = now - self.eye_closed_start_time
        else:
            self.eye_closed_start_time = None
            self.eye_closed_duration = 0.0

        # Classify Drowsiness State
        drowsiness_state = "Alert (Safe)"
        drowsiness_severity = "LOW"

        if self.eye_closed_duration >= self.prolonged_sleep_duration:
            drowsiness_state = "PROLONGED SLEEP (CRITICAL HAZARD)"
            drowsiness_severity = "EMERGENCY"
        elif self.eye_closed_duration >= self.microsleep_min_duration:
            drowsiness_state = "MICRO-SLEEP EPISODE DETECTED"
            drowsiness_severity = "HIGH"
        elif self.eye_closed_duration >= 0.4:
            drowsiness_state = "Sluggish Eye Blink (Fatigued)"
            drowsiness_severity = "MEDIUM"
        elif cnn_fatigue_prob >= 0.65:
            drowsiness_state = "Facial Fatigue / Drowsy"
            drowsiness_severity = "MEDIUM"

        # B. Yawning State
        is_yawning = mar > self.mar_threshold
        if is_yawning:
            if self.yawn_start_time is None:
                self.yawn_start_time = now
            self.yawn_duration = now - self.yawn_start_time
        else:
            self.yawn_start_time = None
            self.yawn_duration = 0.0

        if self.yawn_duration >= self.yawn_min_duration:
            if drowsiness_severity == "LOW":
                drowsiness_state = "YAWNING (EARLY FATIGUE WARNING)"
                drowsiness_severity = "MEDIUM"

        # C. Head Pose Drowsiness / Distraction
        head_nodding = pitch > self.head_nod_pitch or pitch < -self.head_nod_pitch
        gaze_away = abs(yaw) > self.head_yaw_distraction

        if gaze_away:
            if self.gaze_away_start_time is None:
                self.gaze_away_start_time = now
            self.gaze_away_duration = now - self.gaze_away_start_time
        else:
            self.gaze_away_start_time = None
            self.gaze_away_duration = 0.0

        # D. Distraction Classification
        distraction_state = "Attentive (Road Focused)"
        distraction_severity = "LOW"

        if distraction_res["is_distracted"]:
            distraction_state = distraction_res["distraction_type"]
            distraction_severity = "HIGH"
        elif self.gaze_away_duration >= 1.5:
            distraction_state = "Visual Distraction (Looking Away)"
            distraction_severity = "MEDIUM"
        elif distraction_res["phone_detected"]:
            distraction_state = "Phone Detected (Advisory)"
            distraction_severity = "MEDIUM"

        # 4. Composite Driver Risk Index (DRI 0 - 100%)
        # Weighted fusion of all 5 modalities
        dri_score = 0.0

        # Contribution 1: Eye closure / Micro-sleep (Weight: 45)
        if self.eye_closed_duration >= self.prolonged_sleep_duration:
            dri_score += 45.0
        elif self.eye_closed_duration >= self.microsleep_min_duration:
            dri_score += 35.0
        elif self.eye_closed_duration >= 0.4:
            dri_score += 15.0

        # Contribution 2: CNN Fatigue Confidence (Weight: 20)
        dri_score += float(cnn_fatigue_prob * 20.0)

        # Contribution 3: Phone Distraction (Weight: 25)
        if distraction_res["is_distracted"]:
            dri_score += 25.0
        elif distraction_res["phone_detected"]:
            dri_score += 10.0

        # Contribution 4: Yawning (Weight: 10)
        if self.yawn_duration >= self.yawn_min_duration:
            dri_score += 10.0

        # Contribution 5: Head Nod / Gaze Away (Weight: 15)
        if head_nodding:
            dri_score += 15.0
        elif self.gaze_away_duration >= 1.5:
            dri_score += 12.0

        dri_score = min(100.0, round(dri_score, 1))

        # Overall Status Flag
        is_critical_alert = (dri_score >= 60.0) or (self.eye_closed_duration >= self.microsleep_min_duration) or (distraction_res["is_distracted"])

        return {
            "face_detected": face_detected,
            "ear": round(ear, 3),
            "mar": round(mar, 3),
            "pitch": round(pitch, 1),
            "yaw": round(yaw, 1),
            "roll": round(roll, 1),
            "cnn_fatigue_prob": round(cnn_fatigue_prob, 3),
            "eye_closed_duration": round(self.eye_closed_duration, 2),
            "yawn_duration": round(self.yawn_duration, 2),
            "gaze_away_duration": round(self.gaze_away_duration, 2),
            "drowsiness_state": drowsiness_state,
            "drowsiness_severity": drowsiness_severity,
            "distraction_state": distraction_state,
            "distraction_severity": distraction_severity,
            "distraction_res": distraction_res,
            "dri_score": dri_score,
            "is_critical_alert": is_critical_alert,
            "landmarks_2d": landmarks_2d,
        }

    def draw_hud(self, frame_bgr: np.ndarray, res: Dict[str, Any]) -> np.ndarray:
        """
        Renders a full automotive-grade HUD overlay with facial contours,
        telemetry cards, risk gauge, and dynamic alert banners.
        """
        hud = frame_bgr.copy()
        h, w = hud.shape[:2]

        # 1. Draw Landmarks Contours (Eyes & Lips)
        if res["landmarks_2d"] is not None:
            lm = res["landmarks_2d"]

            # Draw Eyes (Cyan when open, Red when closed)
            eye_color = (0, 0, 255) if res["eye_closed_duration"] > 0.3 else (255, 255, 0)
            for idx in self.left_eye_indices + self.right_eye_indices:
                cv2.circle(hud, (lm[idx][0], lm[idx][1]), 2, eye_color, -1)

            # Draw Lips (Orange when normal, Red when yawning)
            lip_color = (0, 0, 255) if res["yawn_duration"] > 0.5 else (0, 165, 255)
            for idx in self.mouth_indices:
                cv2.circle(hud, (lm[idx][0], lm[idx][1]), 2, lip_color, -1)

            # Nose Tip Anchor
            cv2.circle(hud, (lm[1][0], lm[1][1]), 4, (0, 255, 0), -1)

        # 2. Draw Distraction Overlays (Phone boxes)
        for (px1, py1, px2, py2) in res["distraction_res"]["phone_boxes"]:
            cv2.rectangle(hud, (px1, py1), (px2, py2), (0, 0, 255), 3)
            cv2.putText(
                hud,
                f"PHONE ({res['distraction_res']['confidence']*100:.0f}%)",
                (px1, max(20, py1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

        # 3. Top Banner (Alert Dispatcher)
        if res["is_critical_alert"]:
            # Red Strobe Banner
            cv2.rectangle(hud, (0, 0), (w, 55), (0, 0, 220), -1)
            # Pick primary emergency reason
            if res["eye_closed_duration"] >= self.microsleep_min_duration:
                banner_msg = f"! CRITICAL: MICRO-SLEEP EPISODE ({res['eye_closed_duration']:.1f}s) !"
            elif res["distraction_res"]["is_distracted"]:
                banner_msg = f"! DISTRACTION: {res['distraction_state'].upper()} !"
            elif res["drowsiness_severity"] in ("HIGH", "EMERGENCY"):
                banner_msg = f"! ALERT: {res['drowsiness_state'].upper()} !"
            else:
                banner_msg = f"! HIGH RISK DETECTED (DRI: {res['dri_score']:.0f}%) !"

            cv2.putText(hud, banner_msg, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        elif res["drowsiness_severity"] == "MEDIUM" or res["distraction_severity"] == "MEDIUM":
            # Yellow Warning Banner
            cv2.rectangle(hud, (0, 0), (w, 45), (0, 180, 255), -1)
            msg = res["drowsiness_state"] if res["drowsiness_severity"] == "MEDIUM" else res["distraction_state"]
            cv2.putText(hud, f"Warning: {msg}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        else:
            # Green Attentive Banner
            cv2.rectangle(hud, (0, 0), (w, 35), (30, 140, 30), -1)
            cv2.putText(hud, "DRIVER ATTENTIVE & ROAD-FOCUSED", (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # 4. Telemetry Card (Bottom Left)
        overlay = hud.copy()
        cv2.rectangle(overlay, (15, h - 165), (310, h - 15), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, hud, 0.25, 0, hud)
        cv2.rectangle(hud, (15, h - 165), (310, h - 15), (80, 80, 80), 1)

        cv2.putText(hud, "LIVE TELEMETRY (STEP 3)", (25, h - 142), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(hud, f"EAR : {res['ear']:.3f} (Eye Closed: {res['eye_closed_duration']:.1f}s)", (25, h - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(hud, f"MAR : {res['mar']:.3f} (Yawn: {res['yawn_duration']:.1f}s)", (25, h - 98), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(hud, f"Pose: Pitch={res['pitch']:.0f}° | Yaw={res['yaw']:.0f}°", (25, h - 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(hud, f"CNN : Fatigue Confidence={res['cnn_fatigue_prob']*100:.0f}%", (25, h - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(hud, f"Phone: {'YES' if res['distraction_res']['phone_detected'] else 'NO'} ({res['distraction_state']})", (25, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # 5. Automotive Driver Risk Index Gauge (Top Right)
        dri = res["dri_score"]
        gauge_color = (0, 220, 0) if dri < 35 else ((0, 180, 255) if dri < 65 else (0, 0, 255))
        cv2.rectangle(hud, (w - 180, 65), (w - 20, 130), (20, 20, 20), -1)
        cv2.rectangle(hud, (w - 180, 65), (w - 20, 130), gauge_color, 2)
        cv2.putText(hud, "DRIVER RISK INDEX", (w - 170, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(hud, f"{dri:.0f}%", (w - 140, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, gauge_color, 2)

        return hud


# -----------------------------------------------------------------------------
# Standalone Step 3 Live Webcam Demonstration
# -----------------------------------------------------------------------------
def run_live_step3():
    print("=" * 70)
    print(" MULTIMODAL DRIVER DROWSINESS & DISTRACTION SYSTEM (STEP 3)")
    print(" Press 'q' on the camera window to exit.")
    print("=" * 70)

    engine = MultimodalFusionEngine()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[!] Error: Could not access webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally for natural mirror feel
        frame = cv2.flip(frame, 1)

        # Process all 5 modalities
        result = engine.process_frame(frame)

        # Draw Automotive HUD
        display_frame = engine.draw_hud(frame, result)

        # Calculate FPS
        curr_time = time.time()
        fps = 1.0 / max(1e-5, (curr_time - prev_time))
        prev_time = curr_time

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (display_frame.shape[1] - 100, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Multimodal Drowsiness & Distraction Engine (Step 3)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[+] Step 3 session closed.")


if __name__ == "__main__":
    run_live_step3()
