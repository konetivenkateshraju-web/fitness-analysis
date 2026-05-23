"""
Pose Extractor Module

This module wraps the MediaPipe Tasks Vision API to extract 33 3D body landmarks
from images or video frames. It manages the automatic downloading of the `.task` 
model weights and provides simplified methods to process raw RGB frames or Base64 strings.
"""
import os
import base64
import io
import urllib.request
import cv2
import numpy as np
from PIL import Image

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None

class PoseExtractor:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("mediapipe is not installed.")
        
        # Download model if not exists
        MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        MODEL_PATH = "models/pose_landmarker_full.task"

        if not os.path.exists(MODEL_PATH):
            print("Downloading MediaPipe Pose Landmarker model...")
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)

    def process(self, frame_rgb: np.ndarray) -> dict | None:
        """
        Process an RGB image and return raw 33 MediaPipe landmarks.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.pose.detect(mp_image)
        
        if not results.pose_landmarks:
            return None
            
        landmarks = []
        visibility = []
        
        # results.pose_landmarks is a list of poses, each containing 33 landmarks. We take the first pose.
        for landmark in results.pose_landmarks[0]:
            # We return normalised coordinates (x,y,z) as per MediaPipe default
            landmarks.append([landmark.x, landmark.y, landmark.z])
            visibility.append(landmark.visibility if hasattr(landmark, 'visibility') else 0.0)
            
        return {
            "landmarks": landmarks,
            "visibility": visibility
        }

    def process_base64(self, b64_string: str) -> dict | None:
        """
        Process a base64 encoded image string.
        """
        # Handle data URI scheme if present
        if ',' in b64_string:
            b64_string = b64_string.split(',')[1]
            
        try:
            image_data = base64.b64decode(b64_string)
            image = Image.open(io.BytesIO(image_data))
            # Convert to RGB (MediaPipe expects RGB)
            image = image.convert("RGB")
            frame_rgb = np.array(image)
            return self.process(frame_rgb)
        except Exception as e:
            print(f"Error decoding base64 image: {e}")
            return None

    def close(self):
        """Cleanup resources."""
        if hasattr(self, 'pose'):
            self.pose.close()
