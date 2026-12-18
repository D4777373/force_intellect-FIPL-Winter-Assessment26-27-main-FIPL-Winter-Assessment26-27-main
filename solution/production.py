import os
import sys

from .pipeline_final import PredictionPipelineFinal


def create_pipeline():
    """
    Create the configured production prediction pipeline.

    Contextual mode uses semantic retrieval and a local LLM.
    Deterministic mode does not require AI model inference.
    """

    mode = os.getenv(
        "PIPELINE_MODE",
        "contextual",
    ).strip().lower()

    if mode == "deterministic":
        return PredictionPipelineFinal()

    if mode != "contextual":
        raise ValueError(
            "PIPELINE_MODE must be contextual or deterministic"
        )

    model = os.getenv(
        "LOCAL_LLM_MODEL",
        "qwen2.5:3b",
    ).strip()

    threads = int(
        os.getenv("LOCAL_LLM_THREADS", "8")
    )

    timeout = float(
        os.getenv("LOCAL_LLM_TIMEOUT", "12")
    )

    if not model:
        raise ValueError("LOCAL_LLM_MODEL cannot be empty")

    if threads < 1:
        raise ValueError(
            "LOCAL_LLM_THREADS must be positive"
        )

    if not 0 < timeout <= 12:
        raise ValueError(
            "LOCAL_LLM_TIMEOUT must be between 0 and 12 seconds"
        )

    try:
        from .contextual_agent import ContextualAgent

        from .pipeline_contextual import (
            PredictionPipelineContextual,
        )

        agent = ContextualAgent(
            model=model,
            threads=threads,
            timeout=timeout,
        )

        return PredictionPipelineContextual(
            agent=agent,
            review_manual=True,
        )

    except (ImportError, OSError, RuntimeError):

        print(
            "Contextual AI initialization failed. "
            "Using deterministic fallback.",
            file=sys.stderr,
        )

        return PredictionPipelineFinal()
