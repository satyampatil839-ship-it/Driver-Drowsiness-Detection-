"""
Driver Distraction Detection Engine (PyTorch)
=============================================
Detects mobile phone usage and driver distraction states:
  - Phone in Hand (Texting / Browsing)
  - Phone to Ear (Active Call)
  - Attentive / Road Focused

Utilizes:
  - PyTorch TorchVision SSDLite-MobileNetV3 (COCO-trained, CPU optimized)
  - Driver body and head posture spatial geometry
  - Temporal persistence filter (Time-based debounce to eliminate false positives)
"""

from pathlib import Path
import time
from typing import Dict, Any, List, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

# Multi-threading optimization for AMD Ryzen 7 5700U CPU
try:
    torch.set_num_threads(8)
except Exception:
    pass


class DistractionDetector:
    def __init__(
        self,
        phone_conf_threshold: float = 0.35,
        person_conf_threshold: float = 0.40,
        temporal_alert_threshold: float = 1.0,  # seconds before raising alert
        device: str = None,
    ):
        """
        Args:
            phone_conf_threshold: Minimum confidence score to register a mobile phone.
            person_conf_threshold: Minimum confidence score to register the driver.
            temporal_alert_threshold: Minimum continuous duration (sec) with phone to trigger alert.
            device: 'cpu' or 'cuda'.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.phone_conf_threshold = phone_conf_threshold
        self.person_conf_threshold = person_conf_threshold
        self.temporal_alert_threshold = temporal_alert_threshold

        print(f"[+] Loading PyTorch SSDLite-MobileNetV3 Distraction Detector on {self.device}...")
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).to(self.device)
        self.model.eval()

        # COCO Category Indices: 77 = 'cell phone', 1 = 'person'
        self.categories = weights.meta["categories"]
        self.phone_class_idx = self.categories.index("cell phone")
        self.person_class_idx = self.categories.index("person")

        # Preprocessing Transform
        self.transform = T.Compose([
            T.ToTensor(),
        ])

        # Temporal State Tracking
        self.distraction_start_time = None
        self.last_detection_time = None
        self.current_duration = 0.0

        print("[+] DistractionDetector initialized successfully.")

    def analyze_spatial_relationship(
        self,
        phone_box: Tuple[int, int, int, int],
        driver_box: Tuple[int, int, int, int] | None,
        frame_h: int,
        frame_w: int,
    ) -> str:
        """
        Determines the driver's phone usage context based on spatial geometry:
          - 'Phone to Ear (Calling)': Phone is adjacent to the head / cheek.
          - 'Phone in Hand (Texting)': Phone is held in the lower/mid region.
        """
        px1, py1, px2, py2 = phone_box
        phone_cx = (px1 + px2) / 2.0
        phone_cy = (py1 + py2) / 2.0

        if driver_box is not None:
            dx1, dy1, dx2, dy2 = driver_box
            dh = dy2 - dy1
            dw = dx2 - dx1

            # Head region estimate: Top 38% of the driver box
            head_y2 = dy1 + dh * 0.38
            head_cx = (dx1 + dx2) / 2.0

            # Ear-level check: Phone vertical center is in the upper head area
            # and horizontal position is near the lateral edges of the head
            is_ear_level = (py1 < head_y2) and (py2 > dy1)
            dist_to_center = abs(phone_cx - head_cx)
            is_lateral_head = dist_to_center < (dw * 0.6)

            if is_ear_level and is_lateral_head:
                return "Phone to Ear (Calling)"
        else:
            # Fallback when driver box is cropped: upper 40% of frame is head level
            if phone_cy < (frame_h * 0.45):
                return "Phone to Ear (Calling)"

        return "Phone in Hand (Texting)"

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Processes a single video/webcam frame and returns distraction metrics.
        """
        now = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        # PyTorch Object Detection
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self.model(tensor)[0]

        boxes = predictions["boxes"].cpu().numpy()
        labels = predictions["labels"].cpu().numpy()
        scores = predictions["scores"].cpu().numpy()

        detected_phones = []
        detected_persons = []
        max_phone_score = 0.0
        distraction_type = "None"

        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if label == self.phone_class_idx and score >= self.phone_conf_threshold:
                detected_phones.append((x1, y1, x2, y2))
                if score > max_phone_score:
                    max_phone_score = float(score)

            elif label == self.person_class_idx and score >= self.person_conf_threshold:
                detected_persons.append((x1, y1, x2, y2))

        # Select primary driver box (largest person detected)
        driver_box = None
        if len(detected_persons) > 0:
            driver_box = max(detected_persons, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

        # Determine Distraction State & Timing
        phone_present = len(detected_phones) > 0

        if phone_present:
            primary_phone = detected_phones[0]
            distraction_type = self.analyze_spatial_relationship(primary_phone, driver_box, h, w)

            if self.distraction_start_time is None:
                self.distraction_start_time = now
            self.current_duration = now - self.distraction_start_time
            self.last_detection_time = now
        else:
            # Grace period of 0.4 seconds to eliminate single-frame drop flicker
            if self.last_detection_time is not None and (now - self.last_detection_time) > 0.4:
                self.distraction_start_time = None
                self.current_duration = 0.0
                distraction_type = "None"

        is_alert = self.current_duration >= self.temporal_alert_threshold

        # Compute dynamic Distraction Risk Score (0 to 100)
        risk_score = 0
        if phone_present:
            risk_score = min(100, int(40 + (self.current_duration / 3.0) * 60))

        return {
            "phone_detected": phone_present,
            "is_distracted": is_alert,
            "distraction_type": distraction_type,
            "confidence": max_phone_score,
            "duration": round(self.current_duration, 2),
            "risk_score": risk_score,
            "phone_boxes": detected_phones,
            "driver_box": driver_box,
        }

    def draw_overlays(self, frame_bgr: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """
        Draws annotated bounding boxes, status pills, and alert banners onto the frame.
        """
        annotated = frame_bgr.copy()
        h, w = annotated.shape[:2]

        # Draw Driver Box (Subtle Blue / Cyan)
        if result["driver_box"] is not None:
            dx1, dy1, dx2, dy2 = result["driver_box"]
            cv2.rectangle(annotated, (dx1, dy1), (dx2, dy2), (255, 180, 0), 1)
            cv2.putText(
                annotated,
                "Driver Zone",
                (dx1, max(18, dy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 180, 0),
                1,
            )

        # Draw Phone Boxes (Red / High-Visibility Orange)
        for (px1, py1, px2, py2) in result["phone_boxes"]:
            box_color = (0, 0, 255) if result["is_distracted"] else (0, 165, 255)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), box_color, 3)

            label_text = f"PHONE ({result['confidence']*100:.0f}%)"
            cv2.putText(
                annotated,
                label_text,
                (px1, max(20, py1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
            )

        # Draw HUD Alert Banner at Top
        if result["is_distracted"]:
            # Red Alert Banner
            cv2.rectangle(annotated, (0, 0), (w, 50), (0, 0, 220), -1)
            banner_text = f"! DISTRACTION: {result['distraction_type'].upper()} ({result['duration']:.1f}s) !"
            cv2.putText(
                annotated,
                banner_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )
        elif result["phone_detected"]:
            # Yellow Caution Banner (temporal debounce counting)
            cv2.rectangle(annotated, (0, 0), (w, 40), (0, 180, 255), -1)
            banner_text = f"Caution: Mobile Phone Detected ({result['duration']:.1f}s)"
            cv2.putText(
                annotated,
                banner_text,
                (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                2,
            )
        else:
            # Green Safe Status
            cv2.rectangle(annotated, (15, 15), (230, 50), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                "DRIVER ATTENTIVE",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return annotated


# -----------------------------------------------------------------------------
# Standalone Real-Time Webcam Test Routine
# -----------------------------------------------------------------------------
def run_live_test():
    print("=" * 65)
    print(" DISTRACTION DETECTION ENGINE - LIVE WEBCAM TEST")
    print(" Press 'q' to exit the test window.")
    print("=" * 65)

    detector = DistractionDetector(phone_conf_threshold=0.35, temporal_alert_threshold=1.0)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[!] Error: Could not open webcam (index 0).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Failed to capture frame.")
            break

        frame = cv2.flip(frame, 1)

        result = detector.process_frame(frame)
        display_frame = detector.draw_overlays(frame, result)

        curr_time = time.time()
        fps = 1.0 / max(1e-5, (curr_time - prev_time))
        prev_time = curr_time

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (display_frame.shape[1] - 120, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Distraction Detection Engine (Step 2)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[+] Live test ended.")


if __name__ == "__main__":
    run_live_test()
