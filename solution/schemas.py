import json
from functools import lru_cache

from jsonschema import Draft202012Validator, FormatChecker

from .config import SCHEMA_DIR


@lru_cache(maxsize=3)
def get_validator(schema_name):
    path = SCHEMA_DIR / schema_name

    with path.open(encoding="utf-8") as file:
        schema = json.load(file)

    Draft202012Validator.check_schema(schema)

    return Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )


def validate_ticket(ticket):
    get_validator(
        "ticket_input.schema.json"
    ).validate(ticket)


def validate_prediction(prediction):
    get_validator(
        "prediction.schema.json"
    ).validate(prediction)


def validate_metrics(metrics):
    get_validator(
        "metrics.schema.json"
    ).validate(metrics)
