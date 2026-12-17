import argparse
import json

from jsonschema import ValidationError

from .knowledge_base import build_index
from .viewer import view_ticket
from .batch import predict_file
from .evaluation import evaluate_file


def main():

    parser = argparse.ArgumentParser(
        description="Secure ERP Support Ticket Assistant"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    index = commands.add_parser(
        "index",
        help="Build the knowledge-base index"
    )

    index.add_argument(
        "--tickets",
        required=True
    )

    predict = commands.add_parser(
        "predict",
        help="Analyse incoming support tickets"
    )

    predict.add_argument(
        "--input",
        required=True
    )

    predict.add_argument(
        "--output",
        required=True
    )

    evaluate = commands.add_parser(
        "evaluate",
        help="Calculate official evaluation metrics"
    )

    evaluate.add_argument(
        "--gold",
        required=True
    )

    evaluate.add_argument(
        "--out",
        required=True
    )

    view = commands.add_parser(
        "view",
        help="Display authorized ticket information"
    )

    view.add_argument(
        "--predictions",
        required=True
    )

    view.add_argument(
        "--ticket-id",
        required=True
    )

    view.add_argument(
        "--role",
        required=True,
        choices=[
            "client",
            "support",
            "functional",
            "developer"
        ]
    )

    view.add_argument("--user")
    view.add_argument("--assigned-to")

    args = parser.parse_args()

    if args.command == "index":

        try:

            metadata = build_index(
                args.tickets
            )

            print(
                "Knowledge index built successfully."
            )

            print(
                json.dumps(metadata, indent=2)
            )

            return

        except (
            OSError,
            ValueError,
            ValidationError
        ):

            parser.exit(
                status=1,
                message=(
                    "Index build failed. "
                    "Check the input file.\n"
                )
            )

    if args.command == "predict":

        try:

            statistics = predict_file(
                input_path=args.input,
                output_path=args.output,
            )

            print(
                "Prediction batch completed."
            )

            print(
                json.dumps(
                    statistics,
                    indent=2
                )
            )

            return

        except (
            OSError,
            ValueError,
            ValidationError,
            KeyError,
            TypeError
        ):

            parser.exit(
                status=1,
                message=(
                    "Prediction batch failed. "
                    "Check the input, index and "
                    "output permissions.\n"
                )
            )

    if args.command == "evaluate":

        try:

            result, diagnostics = evaluate_file(
                gold_path=args.gold,
                output_path=args.out,
            )

            print("Evaluation completed.")

            print(
                json.dumps(result, indent=2)
            )

            print("\nEvaluation diagnostics:")

            print(
                json.dumps(diagnostics, indent=2)
            )

            return

        except (
            OSError,
            ValueError,
            ValidationError,
            KeyError,
            TypeError
        ):

            parser.exit(
                status=1,
                message=(
                    "Evaluation failed. "
                    "Check dataset, index and output.\\n"
                )
            )

    if args.command == "view":

        try:

            result = view_ticket(
                predictions_path=args.predictions,
                ticket_id=args.ticket_id,
                role=args.role,
                user=args.user,
                assigned_to=args.assigned_to,
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False
                )
            )

            return

        except LookupError:

            parser.exit(
                status=1,
                message=(
                    "Ticket prediction not found.\n"
                )
            )

        except (
            OSError,
            ValueError,
            ValidationError,
            KeyError,
            TypeError
        ):

            parser.exit(
                status=1,
                message=(
                    "Unable to display prediction. "
                    "Check the input file.\n"
                )
            )

    parser.exit(
        status=1,
        message=(
            f"Command '{args.command}' "
            "is not implemented yet.\n"
        )
    )


if __name__ == "__main__":
    main()
