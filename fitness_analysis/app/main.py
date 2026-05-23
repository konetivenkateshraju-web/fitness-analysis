"""
Main API Module

This is the primary FastAPI entry point for the Fitness AI backend.
It defines all HTTP endpoints including video upload/analysis, manual frame analysis,
and evaluation suites. It orchestrates the pipeline: extracting poses with MediaPipe,
classifying biomechanical errors, formatting RAG queries, and returning final JSON data
with annotated video URLs.
"""
import os
import tempfile
import shutil
import cv2
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

# Tell it to look one folder up for the .env file
dotenv_path = os.path.join(os.path.dirname(__file__), '..', '.env')
load_dotenv(dotenv_path)

import sys
# Ensure Python can find our local modules when running from the root directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import uvicorn
from knowledge_base import ExerciseKnowledgeBase
from rag_pipeline import RAGPipeline, REFERENCE_EXPLANATIONS
from pose_extractor import PoseExtractor
from classifier import classify, FormError, RepCounter
from config import EXERCISES, THRESHOLDS
from evaluation import (
    DetectionSample, 
    compute_detection_metrics, 
    run_ablation_study, 
    run_ragas_evaluation,
    LatencyProfiler,
    format_detection_table,
    format_ablation_table
)

app = FastAPI(title="Fitness AI Dissertation Project")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- NEW: Setup Static Directory for Videos ---
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# MediaPipe Skeleton Connections
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), # upper body
    (11, 23), (12, 24), (23, 24),                     # torso
    (23, 25), (24, 26), (25, 27), (26, 28)            # lower body
]

# Singleton instances
_kb = None
_pipe = None
_pose = None

def get_kb():
    global _kb
    if _kb is None: _kb = ExerciseKnowledgeBase()
    return _kb

def get_pipeline():
    global _pipe
    if _pipe is None: _pipe = RAGPipeline(kb=get_kb())
    return _pipe

def get_pose():
    global _pose
    if _pose is None: _pose = PoseExtractor()
    return _pose

# Schemas
class AnalyzeRequest(BaseModel):
    frame_b64: str
    exercise: str
    user_level: str = "beginner"
    side: str = "left"
    condition: str = "rag"

class AnalyzeManualRequest(BaseModel):
    landmarks: List[List[float]]
    exercise: str
    user_level: str = "beginner"
    side: str = "left"
    condition: str = "rag"

class AblationRequest(BaseModel):
    n_cases: int = 3

class DetectionSampleInput(BaseModel):
    exercise: str
    landmarks: List[List[float]]
    true_error_type: str
    true_joint: str
    side: str = "left"

class DetectionRequest(BaseModel):
    samples: List[DetectionSampleInput]

# Endpoints
@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/exercises")
def get_exercises():
    response = {}
    for ex in EXERCISES:
        response[ex] = {
            "errors": list(THRESHOLDS.get(ex, {}).keys()),
            "thresholds": THRESHOLDS.get(ex, {})
        }
    return response

@app.post("/analyze/manual")
def analyze_manual(req: AnalyzeManualRequest):
    profiler = LatencyProfiler()
    if len(req.landmarks) != 33:
        raise HTTPException(status_code=422, detail="Landmarks length must be 33")
    
    with profiler.stage("classify"):
        errors = classify(req.exercise, req.landmarks, req.side)
    
    explanation = ""
    passages_used = []
    
    if errors:
        primary_error = errors[0]
        with profiler.stage("rag_pipeline"):
            pipe = get_pipeline()
            result = pipe.generate(
                error=primary_error,
                user_level=req.user_level,
                condition=req.condition
            )
            explanation = result["explanation"]
            passages_used = result["passages_used"]

    profiler.report()
    return {
        "landmarks": req.landmarks,
        "errors": [err.__dict__ for err in errors],
        "explanation": explanation,
        "passages_used": passages_used,
        "condition": req.condition,
        "latency_ms": profiler.stages,
        "pose_detected": True
    }

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    profiler = LatencyProfiler()
    
    with profiler.stage("pose_extraction"):
        pose = get_pose()
        pose_result = pose.process_base64(req.frame_b64)
        
    if not pose_result:
        profiler.report()
        return {
            "landmarks": [], "errors": [], "explanation": "No pose detected.",
            "passages_used": [], "condition": req.condition,
            "latency_ms": profiler.stages, "pose_detected": False
        }
        
    landmarks = pose_result["landmarks"]
    
    with profiler.stage("classify"):
        errors = classify(req.exercise, landmarks, req.side)
        
    explanation = ""
    passages_used = []
    
    if errors:
        primary_error = errors[0]
        with profiler.stage("rag_pipeline"):
            pipe = get_pipeline()
            result = pipe.generate(
                error=primary_error, user_level=req.user_level, condition=req.condition
            )
            explanation = result["explanation"]
            passages_used = result["passages_used"]

    profiler.report()
    return {
        "landmarks": landmarks, "errors": [err.__dict__ for err in errors],
        "explanation": explanation, "passages_used": passages_used,
        "condition": req.condition, "latency_ms": profiler.stages, "pose_detected": True
    }

@app.post("/evaluate/ablation")
def evaluate_ablation(req: AblationRequest):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")
    
    pipe = get_pipeline()
    n_cases = min(req.n_cases, len(REFERENCE_EXPLANATIONS))
    test_cases = REFERENCE_EXPLANATIONS[:n_cases]
    
    results = run_ablation_study(pipe, test_cases)
    table = format_ablation_table(results)
    
    return {
        "ablation_results": results, "table": table, "n_cases": n_cases
    }

@app.post("/evaluate/ragas")
def evaluate_ragas(req: AblationRequest):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")
    
    pipe = get_pipeline()
    n_cases = min(req.n_cases, len(REFERENCE_EXPLANATIONS))
    test_cases = REFERENCE_EXPLANATIONS[:n_cases]
    
    results = run_ragas_evaluation(pipe, test_cases)
    
    return {
        "ragas_results": results,
        "n_cases": n_cases
    }

@app.post("/evaluate/detection")
def evaluate_detection(req: DetectionRequest):
    eval_samples = []
    for s in req.samples:
        errors = classify(s.exercise, s.landmarks, s.side)
        pred_err_type, pred_joint = "none", "none"
        if errors:
            pred_err_type = errors[0].error_type
            pred_joint = errors[0].joint
            
        eval_samples.append(DetectionSample(
            exercise=s.exercise, true_error_type=s.true_error_type,
            true_joint=s.true_joint, predicted_error_type=pred_err_type,
            predicted_joint=pred_joint
        ))
        
    metrics = compute_detection_metrics(eval_samples)
    table = format_detection_table(metrics)
    return {"metrics": metrics, "table": table, "n_samples": len(req.samples)}

@app.post("/analyze/video")
def analyze_video(
    request: Request,
    file: UploadFile = File(...),
    exercise: str = Form(...),
    user_level: str = Form("beginner"),
    side: str = Form("left"),
    condition: str = Form("rag")
):
    # Normalize exercise input (e.g. "Pushups " -> "pushup")
    exercise = exercise.lower().strip()
    if exercise.endswith('s'):
        exercise = exercise[:-1]
        
    profiler = LatencyProfiler()
    
    filename = file.filename.lower() if file.filename else ""
    if not (filename.endswith('.mp4') or filename.endswith('.mov') or filename.endswith('.avi')):
        raise HTTPException(status_code=400, detail="Unsupported file type. Use mp4, mov, or avi.")
        
    temp_file_path = ""
    try:
        with profiler.stage("file_upload"):
            ext = os.path.splitext(filename)[1] if filename else ".mp4"
            fd, temp_file_path = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, 'wb') as f:
                shutil.copyfileobj(file.file, f)
                
        cap = cv2.VideoCapture(temp_file_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Failed to open video file.")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0: fps = 30
        duration_seconds = total_frames / fps if fps > 0 else 0
        N = max(1, int(fps / 5))
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # --- NEW: Output Video Setup ---
        output_filename = f"annotated_{uuid.uuid4().hex[:8]}.mp4"
        output_filepath = os.path.join("static", output_filename)
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_filepath, fourcc, fps, (width, height))
        
        pose_extractor = get_pose()
        rep_counter = RepCounter(exercise, side)
        error_aggregations = {}
        frames_sampled = 0
        current_frame = 0
        poses_detected = 0
        
        # State variables for drawing text on the video
        current_msg = "Analyzing Posture..."
        current_color = (255, 255, 0) # Cyan in BGR
        
        with profiler.stage("video_processing"):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pose_result = pose_extractor.process(frame_rgb)
                
                if pose_result:
                    poses_detected += 1
                    landmarks = pose_result["landmarks"]
                    rep_counter.update(landmarks)
                    
                    # 1. Draw Skeleton Lines
                    for connection in POSE_CONNECTIONS:
                        start_idx, end_idx = connection
                        if start_idx < len(landmarks) and end_idx < len(landmarks):
                            x1, y1 = int(landmarks[start_idx][0] * width), int(landmarks[start_idx][1] * height)
                            x2, y2 = int(landmarks[end_idx][0] * width), int(landmarks[end_idx][1] * height)
                            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
                    
                    # 2. Draw Skeleton Joints
                    for i in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
                        if i < len(landmarks):
                            cx, cy = int(landmarks[i][0] * width), int(landmarks[i][1] * height)
                            cv2.circle(frame, (cx, cy), 6, (255, 165, 0), -1)
                    
                    # 3. Classify Errors (Every Nth frame)
                    if current_frame % N == 0:
                        frames_sampled += 1
                        errors = classify(exercise, landmarks, side)
                        
                        if errors:
                            current_msg = errors[0].description
                            current_color = (0, 0, 255) # Red for errors
                            
                            for err in errors:
                                deviation = abs(err.measured_angle - err.threshold_angle)
                                err_type = err.error_type
                                
                                if err_type not in error_aggregations:
                                    error_aggregations[err_type] = {
                                        "error": err, "worst_frame": current_frame,
                                        "occurrences": 1, "deviation": deviation
                                    }
                                else:
                                    error_aggregations[err_type]["occurrences"] += 1
                                    if deviation > error_aggregations[err_type]["deviation"]:
                                        error_aggregations[err_type]["error"] = err
                                        error_aggregations[err_type]["worst_frame"] = current_frame
                                        error_aggregations[err_type]["deviation"] = deviation
                        else:
                            current_msg = "Good Form"
                            current_color = (0, 255, 0) # Green for good form
                # 4. Draw Feedback UI on frame (Dynamic Sizing)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8  # Slightly smaller, cleaner text
                thickness = 2
                padding = 15
                
                # Get the exact width and height of the text string
                (text_width, text_height), baseline = cv2.getTextSize(current_msg, font, font_scale, thickness)
                
                # Set starting position (top left corner)
                box_x, box_y = 30, 30
                
                # Calculate perfectly fitted box boundaries
                top_left = (box_x, box_y)
                bottom_right = (box_x + text_width + (padding * 2), box_y + text_height + (padding * 2))
                
                # Draw the fitted black background box
                cv2.rectangle(frame, top_left, bottom_right, (0, 0, 0), -1)
                
                # Draw the text perfectly aligned inside the box
                text_x = box_x + padding
                text_y = box_y + text_height + padding - (baseline // 2)
                cv2.putText(frame, current_msg, (text_x, text_y), font, font_scale, current_color, thickness, cv2.LINE_AA)
                
                # Draw Rep Count and State in top right
                rep_msg = f"Reps: {rep_counter.rep_count}"
                state_msg = f"State: {rep_counter.state}"
                
                (rep_w, rep_h), _ = cv2.getTextSize(rep_msg, font, font_scale, thickness)
                (state_w, state_h), _ = cv2.getTextSize(state_msg, font, font_scale, thickness)
                
                box_w = max(rep_w, state_w) + 30
                box_h = rep_h + state_h + 30
                
                # Draw the background box for Reps and State
                cv2.rectangle(frame, (width - box_w - 20, 20), (width - 10, 20 + box_h), (0, 0, 0), -1)
                
                # Draw the texts
                cv2.putText(frame, rep_msg, (width - box_w - 5, 20 + rep_h + 10), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                cv2.putText(frame, state_msg, (width - box_w - 5, 20 + rep_h + state_h + 20), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                
                # 5. Write frame to physical file
                out.write(frame)
                current_frame += 1
                
        cap.release()
        out.release() # Finish saving the .mp4 file
        
        if poses_detected == 0:
            raise HTTPException(status_code=400, detail="No pose detected in any frame.")
            
        # Determine worst overall error for RAG
        worst_overall_error = None
        max_overall_deviation = -1
        errors_response = []
        
        for err_type, data in error_aggregations.items():
            err = data["error"]
            errors_response.append({
                "error_type": err.error_type, "joint": err.joint, "severity": err.severity,
                "measured_angle": err.measured_angle, "threshold_angle": err.threshold_angle,
                "worst_frame": data["worst_frame"], "occurrences": data["occurrences"]
            })
            if data["deviation"] > max_overall_deviation:
                max_overall_deviation = data["deviation"]
                worst_overall_error = err
                
        explanation = ""
        passages_used = []
        
        if worst_overall_error:
            with profiler.stage("rag_pipeline"):
                pipe = get_pipeline()
                result = pipe.generate(
                    error=worst_overall_error, user_level=user_level, condition=condition
                )
                explanation = result["explanation"]
                passages_used = result["passages_used"]
                
        profiler.report()
        
        return {
            "total_frames_sampled": frames_sampled,
            "duration_seconds": round(duration_seconds, 2),
            "total_reps": rep_counter.rep_count,
            "errors": errors_response,
            "summary_error": worst_overall_error.__dict__ if worst_overall_error else None,
            "explanation": explanation,
            "passages_used": passages_used,
            "condition": condition,
            "latency_ms": profiler.stages,
            "video_url": f"{request.base_url}static/{output_filename}" # <-- The magic link!
        }
        
    finally:
        # Delete the original uploaded file to save space
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)