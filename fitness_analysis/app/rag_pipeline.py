"""
RAG Pipeline Module

This module constructs and executes the prompt for the generative AI model (Gemini).
It formats the detected biomechanical error into a natural language query, retrieves
relevant contextual passages from the `ExerciseKnowledgeBase`, and orchestrates the
call to the Google GenAI client to produce actionable, corrective coaching feedback.
"""
import time
import os
from google import genai
from google.genai import types
from knowledge_base import ExerciseKnowledgeBase

REFERENCE_EXPLANATIONS = [
    "You are experiencing knee valgus, meaning your knees are collapsing inwards. Biomechanically, this shifts the load away from your glutes and quads, placing dangerous shear stress on your ACL and MCL ligaments. To correct this, actively push your knees out against an imaginary band as you ascend.",
    "Your squat depth is insufficient; you are not reaching 90 degrees. This prevents full engagement of the posterior chain, particularly the glutes, and places disproportionate stress on your knees. Sink your hips deeper, imagining you are sitting back into a low chair.",
    "Your trunk is leaning excessively forward during the squat. This shifts your center of mass forward, putting immense compressive forces on your lumbar spine. To fix this, keep your chest up and drive your upper back into the bar.",
    "Your lower back is rounding during the deadlift. This flexion places shearing forces on your intervertebral discs, drastically increasing the risk of injury because the load is absorbed by passive ligaments instead of your muscles. Pull your chest up and squeeze your armpits tight before lifting.",
    "Your hips are rising too fast in the deadlift, causing a stiff-leg compensation. This removes your quadriceps from the lift and overloads your lower back. Focus on leg pressing the floor away, keeping your hips down until the bar passes your knees.",
    "Your hips are sagging during the pushup. This indicates your core is failing to maintain alignment, placing extension stress on your lower back and reducing chest activation. Squeeze your glutes and brace your stomach tightly to maintain a straight line.",
    "Your elbows are flaring out too wide during the pushup. This shifts the load to your anterior deltoids and increases the risk of shoulder impingement. Tuck your elbows closer to your sides, aiming for a 45-degree angle, making an arrow shape with your body.",
    "Your front knee is traveling too far past your toes during the lunge. This increases the shear forces on your patellar tendon and relies too much on your quads. Try to drop your back knee straight down to the floor rather than lunging forward."
]
class RAGPipeline:
    def __init__(self, kb: ExerciseKnowledgeBase, llm_model: str = "gemini-2.5-flash"):
        self.kb = kb
        self.llm_model = llm_model
        # The client automatically picks up the GEMINI_API_KEY from your environment
        self.client = genai.Client()

    def generate(self, error: dict, user_level: str, condition: str) -> dict:
        start_time = time.time()
        retrieval_ms = 0.0
        passages = []
        
        # Prepare the core query based on the error dictionary/dataclass
        if isinstance(error, dict):
            exercise = error.get('exercise', '')
            joint = error.get('joint', '')
            error_type = error.get('error_type', '')
        else:
            exercise = getattr(error, 'exercise', '')
            joint = getattr(error, 'joint', '')
            error_type = getattr(error, 'error_type', '')
        
        query = f"Explain the biomechanical consequences of {error_type} at the {joint} during a {exercise} and how to fix it."
        
        # Step 0: Retrieval (if rag condition)
        if condition == "rag":
            retrieval_start = time.time()
            passages = self.kb.retrieve(query, exercise, joint)
            retrieval_ms = (time.time() - retrieval_start) * 1000

        # Build prompt
        system_msg = "You are an expert biomechanics fitness coach."
        
        if condition == "zero_shot":
            prompt = f"The user is performing a {exercise} and exhibiting {error_type} at the {joint}. Provide a direct explanation and correction for a {user_level} user."
        
        elif condition == "few_shot":
            prompt = f"""The user is performing a {exercise} and exhibiting {error_type} at the {joint}.
Follow these exact steps:
Step 1: Identify the mechanical consequence of the error.
Step 2: Explain why it matters biomechanically.
Step 3: Provide a corrective cue tailored for a {user_level} user.
"""
        elif condition == "rag":
            passages_text = "\n".join([f"[PASSAGE {i+1}] {p}" for i, p in enumerate(passages)])
            prompt = f"""The user is performing a {exercise} and exhibiting {error_type} at the {joint}.
Here is retrieved biomechanical knowledge:
{passages_text}

Follow these exact steps, grounding your explanation strictly in the retrieved passages:
Step 1: Identify the mechanical consequence of the error based on the passages.
Step 2: Explain why it matters biomechanically based on the passages.
Step 3: Provide a corrective cue tailored for a {user_level} user based on the passages.
"""
        else:
            raise ValueError(f"Unknown condition: {condition}")

        # LLM Generation using Gemini
        generation_start = time.time()
        
        response = self.client.models.generate_content(
            model=self.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_msg,
                temperature=0.3,
                max_output_tokens=300,
            )
        )
        
        generation_ms = (time.time() - generation_start) * 1000
        explanation = response.text

        return {
            "explanation": explanation,
            "condition": condition,
            "passages_used": passages,
            "generation_ms": generation_ms,
            "retrieval_ms": retrieval_ms
        }

    def generate_all_conditions(self, error: dict, user_level: str) -> dict:
        return {
            "zero_shot": self.generate(error, user_level, "zero_shot"),
            "few_shot": self.generate(error, user_level, "few_shot"),
            "rag": self.generate(error, user_level, "rag")
        }
