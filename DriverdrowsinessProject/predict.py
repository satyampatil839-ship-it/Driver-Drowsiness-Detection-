"""
Drowsiness Predictor & Inference Engine (PyTorch)
================================================
Loads the trained DrowsinessCNN checkpoint and performs inference
on static test images or webcam frames.
"""

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T

# Import architecture from train_cnn
from train_cnn import DrowsinessCNN, DEFAULT_IMAGE_SIZE


class DrowsinessPredictor:
    def __init__(self, model_path: Path = None, device: str = None):
        if model_path is None:
            model_path = Path(__file__).resolve().parent / "drowsiness_cnn_best.pth"

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found at: {model_path}.\n"
                f"Please train the model first by running: python train_cnn.py"
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load Checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.class_names = checkpoint.get("class_names", ["Active (0)", "Fatigue (1)"])
        self.input_size = checkpoint.get("input_size", DEFAULT_IMAGE_SIZE)

        # Initialize Model
        self.model = DrowsinessCNN(num_classes=len(self.class_names)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Preprocessing Transform
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize(self.input_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        print(f"[+] Loaded DrowsinessCNN from {model_path.name} on {self.device}")

    def predict(self, image_bgr: np.ndarray):
        """
        Runs inference on an OpenCV BGR image (full frame or cropped face).
        
        Returns:
            dict containing:
                - class_idx: 0 (Active) or 1 (Fatigue)
                - label: string label
                - fatigue_prob: float (0.0 to 1.0)
                - confidence: float (0.0 to 1.0)
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        class_idx = int(np.argmax(probs))
        fatigue_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])

        return {
            "class_idx": class_idx,
            "label": self.class_names[class_idx],
            "fatigue_prob": fatigue_prob,
            "confidence": float(probs[class_idx]),
            "raw_probabilities": probs.tolist(),
        }


if __name__ == "__main__":
    import sys
    print("Testing DrowsinessPredictor initialization...")
    try:
        predictor = DrowsinessPredictor()
        # Test with dummy blank frame
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        res = predictor.predict(dummy_frame)
        print("Inference test result on blank frame:", res)
    except FileNotFoundError as e:
        print(e)
