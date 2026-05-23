"""
Classifier Module

This module is responsible for analyzing 3D pose landmarks (extracted via MediaPipe)
and calculating joint angles to classify specific exercise form errors. It contains
the `classify` function which maps calculated angles against defined thresholds, and 
the `RepCounter` state machine which tracks exercise phases to count repetitions.
"""
from dataclasses import dataclass
from typing import List
import numpy as np
import math
from config import THRESHOLDS

@dataclass
class FormError:
    exercise: str
    joint: str
    error_type: str
    severity: str
    measured_angle: float
    threshold_angle: float
    description: str

# MediaPipe Indices
MP_INDICES = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_foot": 31, "right_foot": 32
}

def _calc_angle(a, b, c):
    """Calculate 3D angle between a, b, c (b is vertex)"""
    a = np.array(a[:3])
    b = np.array(b[:3])
    c = np.array(c[:3])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def _calc_vertical_angle(a, b):
    """Calculate angle of line a-b with the vertical axis (y-axis)."""
    # Assuming y is down in image coordinates, vertical vector is [0, 1, 0]
    a = np.array(a[:3])
    b = np.array(b[:3])
    vec = b - a
    vertical = np.array([0, 1, 0])
    cosine_angle = np.dot(vec, vertical) / (np.linalg.norm(vec) * np.linalg.norm(vertical) + 1e-9)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return min(np.degrees(angle), 180 - np.degrees(angle))

def _get_severity(deviation: float) -> str:
    if deviation < 5.0:
        return "mild"
    elif deviation <= 15.0:
        return "moderate"
    else:
        return "severe"

def classify(exercise: str, landmarks: list, side: str = "left") -> List[FormError]:
    errors = []
    
    if not landmarks or len(landmarks) < 33:
        return errors

    # Choose side indices
    prefix = "left_" if side == "left" else "right_"
    shoulder = landmarks[MP_INDICES[f"{prefix}shoulder"]]
    elbow = landmarks[MP_INDICES[f"{prefix}elbow"]]
    wrist = landmarks[MP_INDICES[f"{prefix}wrist"]]
    hip = landmarks[MP_INDICES[f"{prefix}hip"]]
    knee = landmarks[MP_INDICES[f"{prefix}knee"]]
    ankle = landmarks[MP_INDICES[f"{prefix}ankle"]]
    foot = landmarks[MP_INDICES[f"{prefix}foot"]]

    # Opposite side for valgus
    opp_prefix = "right_" if side == "left" else "left_"
    opp_hip = landmarks[MP_INDICES[f"{opp_prefix}hip"]]
    opp_knee = landmarks[MP_INDICES[f"{opp_prefix}knee"]]
    opp_ankle = landmarks[MP_INDICES[f"{opp_prefix}ankle"]]

    th = THRESHOLDS.get(exercise, {})

    if exercise == "squat":
        # 1. Knee Valgus
        valgus_angle = 180.0 - _calc_angle(opp_hip, opp_knee, opp_ankle)
        threshold = th.get("knee_valgus", 10.0)
        if valgus_angle > threshold:
            errors.append(FormError(
                exercise=exercise, joint="knee", error_type="knee_valgus",
                severity=_get_severity(valgus_angle - threshold),
                measured_angle=round(valgus_angle, 1), threshold_angle=threshold,
                description="Knees are caving inwards."
            ))
            
        # 2. Insufficient Depth
        knee_flex = _calc_angle(hip, knee, ankle)
        threshold = th.get("insufficient_depth", {}).get("knee_flex", 90.0)
        if knee_flex > threshold:
            errors.append(FormError(
                exercise=exercise, joint="knee", error_type="insufficient_depth",
                severity=_get_severity(knee_flex - threshold),
                measured_angle=round(knee_flex, 1), threshold_angle=threshold,
                description="Squat depth is insufficient."
            ))
            
        # 3. Excessive Forward Lean
        trunk_lean = _calc_vertical_angle(shoulder, hip)
        threshold = th.get("excessive_forward_lean", {}).get("trunk", 45.0)
        if trunk_lean > threshold:
            errors.append(FormError(
                exercise=exercise, joint="trunk", error_type="excessive_forward_lean",
                severity=_get_severity(trunk_lean - threshold),
                measured_angle=round(trunk_lean, 1), threshold_angle=threshold,
                description="Trunk is leaning too far forward."
            ))

    elif exercise == "deadlift":
        # 1. Round Back
        # Approximate lumbar rounding via shoulder-hip-knee angle relation or just use a simulated calculation for now.
        lumbar_angle = _calc_angle(shoulder, hip, knee) - 100.0 # Approximation of lumbar curve
        threshold = th.get("round_back", {}).get("lumbar", 30.0)
        if lumbar_angle > threshold:
            errors.append(FormError(
                exercise=exercise, joint="lumbar", error_type="round_back",
                severity=_get_severity(lumbar_angle - threshold),
                measured_angle=round(lumbar_angle, 1), threshold_angle=threshold,
                description="Lower back is rounding excessively."
            ))
            
        # 2. Stiff Leg Compensation
        hip_angle = _calc_angle(shoulder, hip, knee)
        threshold = th.get("stiff_leg_compensation", {}).get("hip", 160.0)
        if hip_angle > threshold:
            errors.append(FormError(
                exercise=exercise, joint="hip", error_type="stiff_leg_compensation",
                severity=_get_severity(hip_angle - threshold),
                measured_angle=round(hip_angle, 1), threshold_angle=threshold,
                description="Legs are too stiff during the lift."
            ))

    elif exercise == "pushup":
        # 1. Hip Sag
        body_alignment = 180.0 - _calc_angle(shoulder, hip, ankle)
        threshold = th.get("hip_sag", 10.0)
        # Check if hip is lower than the line connecting shoulder and ankle.
        # Simplified: just checking absolute deviation from 180.
        if body_alignment > threshold:
            errors.append(FormError(
                exercise=exercise, joint="hip", error_type="hip_sag",
                severity=_get_severity(body_alignment - threshold),
                measured_angle=round(body_alignment, 1), threshold_angle=threshold,
                description="Hips are sagging towards the floor."
            ))
            
        # 2. Elbow Flare
        elbow_flare = _calc_angle(wrist, elbow, shoulder)
        threshold = th.get("elbow_flare", 60.0)
        if elbow_flare > threshold:
            errors.append(FormError(
                exercise=exercise, joint="elbow", error_type="elbow_flare",
                severity=_get_severity(elbow_flare - threshold),
                measured_angle=round(elbow_flare, 1), threshold_angle=threshold,
                description="Elbows are flared too wide."
            ))

    elif exercise == "lunge":
        # 1. Knee Past Toe
        knee_x = knee[0]
        toe_x = foot[0]
        normalised_distance = abs(knee_x - toe_x)
        threshold = th.get("knee_past_toe", 0.05)
        # Check if knee is forward relative to toe based on side profile
        if normalised_distance > threshold:
            errors.append(FormError(
                exercise=exercise, joint="knee", error_type="knee_past_toe",
                severity=_get_severity((normalised_distance - threshold) * 100), # scale for severity
                measured_angle=round(normalised_distance, 3), threshold_angle=threshold,
                description="Front knee is traveling past the toes."
            ))
            
        # 2. Excessive Trunk Lean
        trunk_lean = _calc_vertical_angle(shoulder, hip)
        threshold = th.get("excessive_trunk_lean", 20.0)
        if trunk_lean > threshold:
            errors.append(FormError(
                exercise=exercise, joint="trunk", error_type="excessive_trunk_lean",
                severity=_get_severity(trunk_lean - threshold),
                measured_angle=round(trunk_lean, 1), threshold_angle=threshold,
                description="Trunk is leaning too far forward."
            ))

    elif exercise == "plank":
        # 1. Hip Drop & Hip Pike
        body_alignment = 180.0 - _calc_angle(shoulder, hip, ankle)
        # Positive deviation = pike, negative = drop (simplified). Let's use hip y relative to shoulder-ankle line
        y_shoulder = shoulder[1]
        y_ankle = ankle[1]
        y_hip = hip[1]
        expected_y = y_shoulder + (y_ankle - y_shoulder) * 0.5
        
        drop_threshold = th.get("hip_drop", 10.0)
        pike_threshold = th.get("hip_pike", 15.0)
        
        if body_alignment > drop_threshold and y_hip > expected_y: # y increases downwards in images usually
            errors.append(FormError(
                exercise=exercise, joint="hip", error_type="hip_drop",
                severity=_get_severity(body_alignment - drop_threshold),
                measured_angle=round(body_alignment, 1), threshold_angle=drop_threshold,
                description="Hips are dropping."
            ))
        elif body_alignment > pike_threshold and y_hip < expected_y:
            errors.append(FormError(
                exercise=exercise, joint="hip", error_type="hip_pike",
                severity=_get_severity(body_alignment - pike_threshold),
                measured_angle=round(body_alignment, 1), threshold_angle=pike_threshold,
                description="Hips are hiked up too high."
            ))

    return errors

class RepCounter:
    def __init__(self, exercise: str, side: str = "left"):
        self.exercise = exercise
        self.side = side
        self.state = "UP"
        self.rep_count = 0
        
    def update(self, landmarks: list):
        if not landmarks or len(landmarks) < 33:
            return
            
        prefix = "left_" if self.side == "left" else "right_"
        
        try:
            if self.exercise in ["squat", "lunge"]:
                hip = landmarks[MP_INDICES[f"{prefix}hip"]]
                knee = landmarks[MP_INDICES[f"{prefix}knee"]]
                ankle = landmarks[MP_INDICES[f"{prefix}ankle"]]
                angle = _calc_angle(hip, knee, ankle)
                up_thresh, down_thresh = 150.0, 90.0
                
            elif self.exercise == "deadlift":
                shoulder = landmarks[MP_INDICES[f"{prefix}shoulder"]]
                hip = landmarks[MP_INDICES[f"{prefix}hip"]]
                knee = landmarks[MP_INDICES[f"{prefix}knee"]]
                angle = _calc_angle(shoulder, hip, knee)
                up_thresh, down_thresh = 150.0, 90.0
                
            elif self.exercise == "pushup":
                shoulder = landmarks[MP_INDICES[f"{prefix}shoulder"]]
                elbow = landmarks[MP_INDICES[f"{prefix}elbow"]]
                wrist = landmarks[MP_INDICES[f"{prefix}wrist"]]
                angle = _calc_angle(shoulder, elbow, wrist)
                up_thresh, down_thresh = 140.0, 100.0
            else:
                return # Unsupported for reps (like plank)
        except Exception:
            return
            
        if self.state == "UP" and angle <= down_thresh:
            self.state = "DOWN"
        elif self.state == "DOWN" and angle >= up_thresh:
            self.state = "UP"
            self.rep_count += 1
