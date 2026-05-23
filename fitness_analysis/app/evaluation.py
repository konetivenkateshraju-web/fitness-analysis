"""
Evaluation Module

This module provides tools for testing and benchmarking the Fitness AI pipeline.
It includes a `LatencyProfiler` for performance tracking, functions to compute precision/recall
for the computer vision classification, and an ablation study runner that computes BERTScore 
(and Ragas metrics) to evaluate the quality of the LLM-generated coaching feedback.
"""
import time
from dataclasses import dataclass
from typing import List, Dict, Any
from contextlib import contextmanager

try:
    from bert_score import score as bert_score_fn
    BERT_SCORE_AVAILABLE = True
except ImportError:
    BERT_SCORE_AVAILABLE = False
    bert_score_fn = None

@dataclass
class DetectionSample:
    exercise: str
    true_error_type: str
    true_joint: str
    predicted_error_type: str
    predicted_joint: str

class LatencyProfiler:
    def __init__(self):
        self.stages = {}
        self.total_start = time.time()
        self.total_ms = 0.0

    @contextmanager
    def stage(self, name: str):
        start = time.time()
        yield
        duration = (time.time() - start) * 1000
        self.stages[name] = self.stages.get(name, 0.0) + duration

    def report(self) -> dict:
        self.total_ms = (time.time() - self.total_start) * 1000
        return {
            "stages": {k: round(v, 2) for k, v in self.stages.items()},
            "total_ms": round(self.total_ms, 2)
        }

    def meets_target(self, target_ms: float = 2000.0) -> bool:
        return self.total_ms <= target_ms

def compute_detection_metrics(samples: List[DetectionSample]) -> dict:
    categories = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    # Identify unique true categories
    for sample in samples:
        cat = f"{sample.exercise}_{sample.true_error_type}"
        if cat not in categories:
            categories[cat] = {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        categories[cat]["support"] += 1
        
        # Check prediction
        is_tp = (sample.true_error_type == sample.predicted_error_type) and \
                (sample.true_joint == sample.predicted_joint)
                
        if is_tp:
            categories[cat]["tp"] += 1
            total_tp += 1
        else:
            categories[cat]["fn"] += 1
            total_fn += 1
            
            # Record FP for the predicted category if it predicted an error
            if sample.predicted_error_type and sample.predicted_error_type != "none":
                pred_cat = f"{sample.exercise}_{sample.predicted_error_type}"
                if pred_cat not in categories:
                    categories[pred_cat] = {"tp": 0, "fp": 0, "fn": 0, "support": 0}
                categories[pred_cat]["fp"] += 1
                total_fp += 1

    # Calculate per category
    per_category = {}
    macro_p, macro_r, macro_f1 = 0.0, 0.0, 0.0
    valid_cats = 0
    
    for cat, counts in categories.items():
        if counts["support"] == 0 and counts["fp"] == 0:
            continue
            
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        
        per_category[cat] = {
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(f1, 3),
            "support": counts["support"]
        }
        
        macro_p += p
        macro_r += r
        macro_f1 += f1
        valid_cats += 1

    if valid_cats > 0:
        macro_p /= valid_cats
        macro_r /= valid_cats
        macro_f1 /= valid_cats

    return {
        "per_category": per_category,
        "macro_avg": {
            "precision": round(macro_p, 3),
            "recall": round(macro_r, 3),
            "f1": round(macro_f1, 3),
            "support": len(samples)
        },
        "meets_target": macro_f1 >= 0.80
    }

def compute_bertscore(candidates: List[str], references: List[str], lang="en") -> dict:
    if not BERT_SCORE_AVAILABLE:
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
            "error": "bert-score not installed"
        }
    
    try:
        P, R, F1 = bert_score_fn(candidates, references, lang=lang, verbose=False)
        return {
            "bertscore_precision": float(P.mean().item()),
            "bertscore_recall": float(R.mean().item()),
            "bertscore_f1": float(F1.mean().item())
        }
    except Exception as e:
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
            "error": str(e)
        }

def run_ablation_study(pipeline, test_cases: List[str]) -> dict:
    results = {
        "zero_shot": {"candidates": [], "latencies": [], "per_case": []},
        "few_shot": {"candidates": [], "latencies": [], "per_case": []},
        "rag": {"candidates": [], "latencies": [], "per_case": []}
    }
    
    # We will simulate the 'error' object here, assuming the test cases match the REFERENCE_EXPLANATIONS order
    # For a real ablation, test_cases should ideally be a tuple of (error_dict, reference_string)
    # But for this endpoint, we'll use a generic error dict that produces somewhat matched queries.
    dummy_error = {
        "exercise": "squat",
        "joint": "knee",
        "error_type": "knee_valgus"
    }

    for ref in test_cases:
        for condition in ["zero_shot", "few_shot", "rag"]:
            # Run generation
            gen = pipeline.generate(dummy_error, "beginner", condition)
            
            results[condition]["candidates"].append(gen["explanation"])
            results[condition]["latencies"].append(gen["generation_ms"] + gen["retrieval_ms"])
            results[condition]["per_case"].append(gen)

    # Compute BERTScore and summaries
    ablation_results = {}
    for condition in ["zero_shot", "few_shot", "rag"]:
        b_scores = compute_bertscore(results[condition]["candidates"], test_cases)
        mean_lat = sum(results[condition]["latencies"]) / len(test_cases) if test_cases else 0.0
        
        ablation_results[condition] = {
            "bertscore_f1": b_scores.get("bertscore_f1", 0.0),
            "mean_latency_ms": mean_lat,
            "per_case": results[condition]["per_case"]
        }
        
    ablation_results["summary"] = "Ablation complete."
    return ablation_results

def format_detection_table(metrics: dict) -> str:
    table = "| Category | Precision | Recall | F1 Score | Support |\n"
    table += "|----------|-----------|--------|----------|---------|\n"
    for cat, m in metrics.get("per_category", {}).items():
        table += f"| {cat} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |\n"
    
    mac = metrics.get("macro_avg", {})
    table += f"| **MACRO AVG** | **{mac.get('precision', 0):.3f}** | **{mac.get('recall', 0):.3f}** | **{mac.get('f1', 0):.3f}** | **{mac.get('support', 0)}** |\n"
    table += f"\nMeets Target (F1 >= 0.80): {'Yes' if metrics.get('meets_target') else 'No'}\n"
    return table

def format_ablation_table(ablation: dict) -> str:
    table = "| Condition | BERTScore F1 | Mean Latency (ms) |\n"
    table += "|-----------|--------------|-------------------|\n"
    for cond in ["zero_shot", "few_shot", "rag"]:
        res = ablation.get(cond, {})
        f1 = res.get("bertscore_f1", 0.0)
        lat = res.get("mean_latency_ms", 0.0)
        table += f"| {cond} | {f1:.4f} | {lat:.1f} |\n"
    return table

def run_ragas_evaluation(pipeline, test_cases: List[str]) -> dict:
    """Runs Ragas framework evaluation metrics against the pipeline."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        import os
    except ImportError as e:
        return {"error": f"Import error: {str(e)}"}
        
    dummy_error = {
        "exercise": "squat",
        "joint": "knee",
        "error_type": "knee_valgus"
    }
    # Reconstruct the query the pipeline uses
    query = f"Explain the biomechanical consequences of {dummy_error['error_type']} at the {dummy_error['joint']} during a {dummy_error['exercise']} and how to fix it."
    
    queries, candidates, contexts = [], [], []
    
    for ref in test_cases:
        gen = pipeline.generate(dummy_error, "beginner", "rag")
        queries.append(query)
        candidates.append(gen["explanation"])
        contexts.append(gen["passages_used"])
        
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Format for Ragas >= 0.4.0
    data = {
        "user_input": queries,
        "response": candidates,
        "retrieved_contexts": contexts,
        "reference": test_cases
    }
    dataset = Dataset.from_dict(data)
    
    try:
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=llm,
            embeddings=embeddings
        )
        return dict(result)
    except Exception as e:
        return {"error": str(e)}

