# Fitness AI Dissertation Project

This repository contains the backend for a college dissertation project focusing on an AI-powered fitness form analysis and correction system using a RAG (Retrieval-Augmented Generation) pipeline.

## Features

- **MediaPipe Pose Extraction**: Fast, lightweight pose estimation.
- **Form Error Classification**: Custom biomechanical threshold logic for squats, deadlifts, pushups, lunges, and planks.
- **RAG Pipeline**: Integrates a vector database (ChromaDB) with expert biomechanics knowledge and GPT-4o for producing targeted, accurate corrective cues.
- **Evaluation Module**: Built-in endpoints for computing detection precision/recall/F1 and conducting BERTScore ablation studies (Zero-shot vs Few-shot vs RAG).

## Installation

```bash
# Create a virtual environment
python -m venv venv
# Activate it (Windows)
.\venv\Scripts\activate
# Activate it (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Application

Set your OpenAI API key and run the FastAPI application:

```bash
# Mac / Linux
export OPENAI_API_KEY=sk-your-key-here
uvicorn app.main:app --reload --port 8000

# Windows (PowerShell)
$env:OPENAI_API_KEY="sk-your-key-here"
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.

## API Endpoints

- `POST /analyze`: Full pipeline (base64 frame -> pose -> classify -> RAG).
- `POST /analyze/manual`: Pre-supplied 33x3 landmarks -> classify -> RAG.
- `POST /evaluate/ablation`: BERTScore ablation study.
- `POST /evaluate/detection`: Precision/recall/F1 on labelled samples.
- `GET /exercises`: List supported exercises and their thresholds.
- `GET /health`: Liveness check.
