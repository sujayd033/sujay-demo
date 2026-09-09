"""Main entry point for Sentiment Analysis on Product Reviews."""

import argparse
import sys

from src.predict import main as predict_main
from src.train import train


def main():
    parser = argparse.ArgumentParser(
        description="Sentiment Analysis on Product Reviews",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train
  python main.py predict "This product is amazing!"
  python main.py predict --file data/sample_reviews.csv
        """,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the sentiment model")
    train_parser.add_argument("--test-size", type=float, default=0.2)

    predict_parser = subparsers.add_parser("predict", help="Predict review sentiment")
    predict_parser.add_argument("review", nargs="?", help="Review text")
    predict_parser.add_argument("--file", help="CSV file with reviews")

    args = parser.parse_args()

    if args.command == "train":
        train(test_size=args.test_size)
    elif args.command == "predict":
        sys.argv = ["predict"]
        if args.review:
            sys.argv.append(args.review)
        if args.file:
            sys.argv.extend(["--file", args.file])
        predict_main()


if __name__ == "__main__":
    main()
