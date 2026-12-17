import argparse
import json

from .knowledge_base import build_index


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

    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)

    evaluate = commands.add_parser(
        "evaluate",
        help="Calculate official evaluation metrics"
    )

    evaluate.add_argument("--gold", required=True)
    evaluate.add_argument("--out", required=True)

    view = commands.add_parser(
        "view",
        help="Display authorized ticket information"
    )

    view.add_argument("--predictions", required=True)
    view.add_argument("--ticket-id", required=True)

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
            metadata = build_index(args.tickets)

            print("Knowledge index built successfully.")

            print(json.dumps(
                metadata,
                indent=2
            ))

            return

        except (OSError, ValueError):
            parser.exit(
                status=1,
                message="Index build failed. Check the input file.\n"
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
