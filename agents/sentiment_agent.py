"""
Deterministic Sentiment Analysis Agent (PhoBERT-based)

This agent performs STRICTLY DETERMINISTIC, SUPERVISED sentiment
classification using a pre-fine-tuned PhoBERT model.

Key properties:
- No generative LLMs
- No prompt-based inference
- No training or fine-tuning logic
- Uses frozen, versioned weights only
"""

import sys
import os

# Ensure project root on sys.path if needed (for logger, config, etc.)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from utils.logger import get_logger


class SentimentAnalysisAgent:
    """
    Deterministic sentiment analysis agent using a pre-fine-tuned PhoBERT model.

    - Model: phobert-sentiment-v1 (3-class: Negative / Neutral / Positive)
    - Inference only, no training/fine-tuning
    - All parameters frozen, model in eval() mode
    """

    MODEL_NAME = "winvoker/phobert-base-sentiment"
    MAX_LENGTH = 256

    INDEX_TO_LABEL = {
        0: "Negative",
        1: "Neutral",
        2: "Positive",
    }

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the sentiment analysis agent.

        Args:
            config: Optional configuration dictionary (currently unused but kept
                    for interface compatibility and future extension).
        """
        self.config = config or {}
        self.logger = get_logger("sentiment_agent")

        # Detect device (CUDA if available, else CPU)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.logger.info("Using CUDA for sentiment analysis")
        else:
            self.device = torch.device("cpu")
            self.logger.info("Using CPU for sentiment analysis")

        # Load tokenizer and model
        try:
            self.logger.info(f"Loading tokenizer: {self.MODEL_NAME}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)

            self.logger.info(f"Loading model: {self.MODEL_NAME}")
            self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
        except Exception as e:
            msg = f"Failed to load sentiment model '{self.MODEL_NAME}': {e}"
            self.logger.error(msg)
            raise RuntimeError(msg)

        # Move model to device
        self.model.to(self.device)

        # Freeze all parameters explicitly
        for param in self.model.parameters():
            param.requires_grad = False

        # Set model to eval mode (disable dropout, etc.)
        self.model.eval()

        self.logger.info(
            f"SentimentAnalysisAgent initialized with model={self.MODEL_NAME} on device={self.device}"
        )

    # ---------------------------------------------------------------------
    # Single-text inference
    # ---------------------------------------------------------------------
    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment for a single input text.

        Args:
            text: Input text to analyze

        Returns:
            Dict with:
            {
              "sentiment_label": "<Negative|Neutral|Positive>",
              "confidence_score": <float between 0 and 1>,
              "model_version": "phobert-sentiment-v1",
              "inference_method": "supervised_classification"
            }
        """
        if not isinstance(text, str):
            raise ValueError("Input 'text' must be a string")

        # Reuse batch_analyze for consistent behavior
        results = self.batch_analyze([text])
        return results[0]

    # ---------------------------------------------------------------------
    # Batch inference
    # ---------------------------------------------------------------------
    def batch_analyze(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Analyze sentiment for a batch of texts.

        Args:
            texts: List of input texts

        Returns:
            List of dicts in the same format as analyze()
        """
        if not isinstance(texts, list):
            raise ValueError("Input 'texts' must be a list of strings")

        if len(texts) == 0:
            return []

        # Ensure all elements are strings
        for i, t in enumerate(texts):
            if not isinstance(t, str):
                raise ValueError(f"Element at index {i} is not a string")

        # Tokenize batch
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )

        # Move tensors to correct device
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        # Inference (deterministic, no grad)
        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits  # shape: (batch_size, num_labels)
            probs = F.softmax(logits, dim=-1)  # probabilities per class

        results: List[Dict[str, Any]] = []
        for i in range(len(texts)):
            class_probs = probs[i]  # shape: (num_labels,)
            # Get argmax index deterministically
            idx = int(torch.argmax(class_probs).item())
            confidence = float(class_probs[idx].item())

            label = self.INDEX_TO_LABEL.get(idx, "Neutral")

            result = {
                "sentiment_label": label,
                "confidence_score": confidence,
                "model_version": self.MODEL_NAME,
                "inference_method": "supervised_classification",
            }
            results.append(result)

        return results
