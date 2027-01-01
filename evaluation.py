"""Previously reported RAGAS results, not a new evaluation of this application."""
import pandas as pd

HISTORICAL_SCORES = [
    ("Faithfulness", 1.0000, 1.0000),
    ("Answer Relevancy", 0.9745, 0.9360),
    ("Context Precision", 1.0000, 0.8611),
    ("Context Recall", 1.0000, 0.6667),
]
METRIC_DESCRIPTIONS = {
    "Faithfulness": "Whether generated claims are supported by the retrieved context.",
    "Answer Relevancy": "How well the answer addresses the question.",
    "Context Precision": "Whether the retrieved passages are relevant and ranked well.",
    "Context Recall": "Whether the retrieved context covers the needed evidence.",
}


def historical_results():
    df = pd.DataFrame(HISTORICAL_SCORES, columns=["Metric", "Basic RAG", "Advanced RAG"])
    df["Difference"] = (df["Advanced RAG"] - df["Basic RAG"]).round(4)
    return df
