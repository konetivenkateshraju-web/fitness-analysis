"""
Configuration Module

This file contains global configuration settings for the Fitness AI application.
It defines the list of supported exercises and specifies the biomechanical threshold
angles (in degrees or normalized units) used by the classifier to detect form errors
such as knee valgus, insufficient depth, and hip sag.
"""

# app/config.py

EXERCISES = [
    "squat",
    "deadlift",
    "pushup",
    "lunge",
    "plank"
]

# Angles are in degrees unless otherwise specified.
THRESHOLDS = {
    "squat": {
        "knee_valgus": 10.0,
        "insufficient_depth": {"knee_flex": 90.0},
        "excessive_forward_lean": {"trunk": 45.0}
    },
    "deadlift": {
        "round_back": {"lumbar": 30.0},
        "stiff_leg_compensation": {"hip": 160.0}
    },
    "pushup": {
        "hip_sag": 10.0,
        "elbow_flare": 60.0
    },
    "lunge": {
        "knee_past_toe": 0.05, # normalised distance
        "excessive_trunk_lean": 20.0
    },
    "plank": {
        "hip_drop": 10.0,
        "hip_pike": 15.0
    }
}
