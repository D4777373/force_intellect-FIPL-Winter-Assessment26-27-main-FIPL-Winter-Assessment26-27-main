import copy

import pytest

from solution.production import create_pipeline

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


def without_telemetry(prediction):

    result = copy.deepcopy(prediction)

    result.pop("telemetry", None)

    return result


def test_deterministic_production_mode(monkeypatch):

    monkeypatch.setenv(
        "PIPELINE_MODE",
        "deterministic",
    )

    pipeline = create_pipeline()

    assert isinstance(
        pipeline,
        PredictionPipelineFinal,
    )

    result = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post."
        )
    )

    validate_prediction(result)


def test_invalid_production_mode(monkeypatch):

    monkeypatch.setenv(
        "PIPELINE_MODE",
        "invalid",
    )

    with pytest.raises(ValueError):

        create_pipeline()


def test_invalid_timeout(monkeypatch):

    monkeypatch.setenv(
        "PIPELINE_MODE",
        "contextual",
    )

    monkeypatch.setenv(
        "LOCAL_LLM_TIMEOUT",
        "30",
    )

    with pytest.raises(ValueError):

        create_pipeline()


def test_invalid_thread_count(monkeypatch):

    monkeypatch.setenv(
        "PIPELINE_MODE",
        "contextual",
    )

    monkeypatch.setenv(
        "LOCAL_LLM_THREADS",
        "0",
    )

    with pytest.raises(ValueError):

        create_pipeline()


def test_semantic_initialization_failure(
    monkeypatch,
):

    import solution.pipeline_contextual as contextual

    def unavailable(*args, **kwargs):

        raise OSError(
            "Semantic model unavailable"
        )

    monkeypatch.setenv(
        "PIPELINE_MODE",
        "contextual",
    )

    monkeypatch.setattr(
        contextual,
        "PredictionPipelineContextual",
        unavailable,
    )

    pipeline = create_pipeline()

    assert isinstance(
        pipeline,
        PredictionPipelineFinal,
    )


def test_llm_failure_preserves_original_answer():

    from solution.contextual_agent import (
        ContextualAgent,
    )

    from solution.pipeline_contextual import (
        PredictionPipelineContextual,
    )

    def unavailable(payload):

        raise TimeoutError()

    agent = ContextualAgent(
        transport=unavailable,
    )

    pipeline = PredictionPipelineContextual(
        agent=agent,
    )

    ticket = make_ticket(
        "The customer invoice printout excludes "
        "the reduction in price we agreed."
    )

    baseline = pipeline.baseline.predict(
        ticket
    )

    result = pipeline.predict(ticket)

    validate_prediction(result)

    assert agent.stats["attempted"] == 1

    assert agent.stats["timeout"] == 1

    assert (
        without_telemetry(result)
        == without_telemetry(baseline)
    )


def test_production_cli_uses_pipeline(
    monkeypatch,
    capsys,
):

    import sys
    import solution.__main__ as cli

    sentinel = object()

    monkeypatch.setattr(
        cli,
        "create_pipeline",
        lambda: sentinel,
    )

    def fake_predict(
        input_path,
        output_path,
        pipeline=None,
    ):

        assert pipeline is sentinel

        assert input_path == "input.jsonl"

        assert output_path == "output.jsonl"

        return {
            "predictions": 1,
        }

    monkeypatch.setattr(
        cli,
        "predict_file",
        fake_predict,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solution",
            "predict",
            "--input",
            "input.jsonl",
            "--output",
            "output.jsonl",
        ],
    )

    cli.main()

    output = capsys.readouterr()

    assert (
        "Prediction batch completed"
        in output.out
    )


def test_evaluation_cli_uses_pipeline(
    monkeypatch,
    capsys,
):

    import sys
    import solution.__main__ as cli

    sentinel = object()

    monkeypatch.setattr(
        cli,
        "create_pipeline",
        lambda: sentinel,
    )

    def fake_evaluate(
        gold_path,
        output_path,
        pipeline=None,
    ):

        assert pipeline is sentinel

        assert gold_path == "gold.json"

        assert output_path == "metrics.json"

        return (
            {"metrics": {}},
            {"test": True},
        )

    monkeypatch.setattr(
        cli,
        "evaluate_file",
        fake_evaluate,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solution",
            "evaluate",
            "--gold",
            "gold.json",
            "--out",
            "metrics.json",
        ],
    )

    cli.main()

    output = capsys.readouterr()

    assert (
        "Evaluation completed"
        in output.out
    )
