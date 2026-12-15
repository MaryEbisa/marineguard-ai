"""Grounded ecological triage advisor combining YOLO + XGBoost outputs with RAG."""

import json
import os
from typing import Any, Dict, List, Optional

from rag_retriever import MarineDebrisRAGRetriever


SYSTEM_INSTRUCTION = """You are MarineGuard AI's Ecological Triage Advisor.
Your job is to explain underwater marine debris detections and priority scores clearly,
accurately, and transparently using ONLY the provided model output and retrieved reference passages.

Strict rules:
1. Never invent numbers, detections, confidence scores, or policies not present in the input.
2. Clearly separate Model Estimates (YOLOv8n detections and XGBoost v2 provisional 0-100 proxy score)
   from Reference Guidance (retrieved chunks from IUCN, MARPOL Annex V, NOAA, etc.).
3. Explicitly note that the 0-100 priority score is a rule-derived proxy urgency score from
   annotation-level risk criteria, not direct field ecological ground truth.
4. Cite retrieved chunks using [source_file | section] whenever stating ecological or regulatory points.
5. If a detected class or question is not covered by the retrieved chunks, say so plainly.
"""


class EcologicalTriageAdvisor:
    """Generates cited ecological explanations from prediction dicts and retrieved RAG chunks."""

    def __init__(
        self,
        retriever: MarineDebrisRAGRetriever,
        gemini_api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
    ) -> None:
        self.retriever = retriever
        self.model_name = model_name
        self.api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self._client = None

        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    def _build_context_payload(
        self, prediction: Dict[str, Any], chunks: List[Dict[str, Any]]
    ) -> str:
        compact_pred = {
            "image_name": prediction.get("image_name"),
            "priority_score": prediction.get("priority_score"),
            "priority_band": prediction.get("priority_band"),
            "detections": prediction.get("detections", []),
            "key_features": {
                k: prediction.get("scene_features", {}).get(k)
                for k in [
                    "total_detections",
                    "total_area_ratio",
                    "entanglement_count",
                    "plastic_count",
                    "weighted_hazard_score",
                    "adj_weighted_hazard",
                ]
                if k in prediction.get("scene_features", {})
            },
        }
        formatted_chunks = [
            {
                "citation": f"[{c['source_file']} | {c['section']}]",
                "similarity": c.get("similarity"),
                "text": c["text"],
            }
            for c in chunks
        ]
        return (
            "MODEL_PREDICTION_JSON:\n"
            + json.dumps(compact_pred, indent=2)
            + "\n\nRETRIEVED_REFERENCE_CHUNKS:\n"
            + json.dumps(formatted_chunks, indent=2)
        )

    def _fallback_grounded_summary(
        self, prediction: Dict[str, Any], chunks: List[Dict[str, Any]]
    ) -> str:
        """Deterministic grounded response when no LLM client is configured."""
        img = prediction.get("image_name", "unknown_image")
        score = prediction.get("priority_score", "N/A")
        band = prediction.get("priority_band", "Unknown")
        dets = prediction.get("detections", [])

        if dets:
            det_summary = ", ".join(
                f"{d['class_name']} (conf={d['confidence']:.2f})" for d in dets
            )
        else:
            det_summary = "no debris boxes above threshold"

        lines = [
            f"### Triage Summary for `{img}`",
            f"- **Model Output:** Provisional priority score **{score}/100 ({band})** "
            f"(rule-derived proxy target, not field ground truth). Detections: {det_summary}.",
            "- **Grounded Reference Notes:**",
        ]
        for c in chunks:
            cite = f"[{c['source_file']} | {c['section']}]"
            lines.append(f"  - {c['text']} {cite}")
        return "\n".join(lines)

    def advise(
        self,
        prediction: Dict[str, Any],
        user_question: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Retrieve relevant passages and generate a grounded explanation."""
        if user_question and user_question.strip():
            det_classes = ", ".join(
                sorted({d["class_name"].replace("_", " ") for d in prediction.get("detections", [])})
            )
            query = f"{user_question.strip()} | Detected debris: {det_classes or 'none'}"
            chunks = self.retriever.retrieve(query=query, top_k=top_k)
        else:
            chunks = self.retriever.retrieve_for_prediction(prediction, top_k=top_k)

        payload = self._build_context_payload(prediction, chunks)
        prompt = (
            payload
            + "\n\nUSER_QUESTION:\n"
            + (
                user_question.strip()
                if user_question and user_question.strip()
                else "Provide a concise ecological triage assessment, why this priority band applies, and key mitigation considerations."
            )
        )

        used_llm = False
        if self._client is not None:
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config={"system_instruction": SYSTEM_INSTRUCTION, "temperature": 0.2},
                )
                if getattr(response, "text", None):
                    explanation = response.text.strip()
                    used_llm = True
                else:
                    explanation = self._fallback_grounded_summary(prediction, chunks)
            except Exception as exc:
                explanation = (
                    self._fallback_grounded_summary(prediction, chunks)
                    + f"\n\n*(LLM fallback used due to API error: {exc})*"
                )
        else:
            explanation = self._fallback_grounded_summary(prediction, chunks)

        return {
            "image_name": prediction.get("image_name"),
            "priority_score": prediction.get("priority_score"),
            "priority_band": prediction.get("priority_band"),
            "used_llm": used_llm,
            "explanation": explanation,
            "citations": [
                {
                    "source_file": c["source_file"],
                    "section": c["section"],
                    "similarity": c.get("similarity"),
                }
                for c in chunks
            ],
        }
