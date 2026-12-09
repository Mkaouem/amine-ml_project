"""Command-line entry point for the ML pipeline (Atelier 2).

Examples:
    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate
    python3 main.py --predict
"""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="ML pipeline")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument(
        "--predict", action="store_true", help="Predict on the test set"
    )
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.prepare:
        x_train, x_test, y_train, y_test = prepare_data()
        print("Data prepared.")
        print(f"Train shape: {x_train.shape} | Test shape: {x_test.shape}")

    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model, run_id = train_model(x_train, y_train)
        save_model(model)
        evaluate_model(model, x_test, y_test, run_id=run_id)
        print(f"Model trained and saved (MLflow run {run_id}).")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        predictions = predict(x_test)
        print(f"First 10 predictions: {predictions[:10]}")

    if args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model, run_id = train_model(x_train, y_train)
        save_model(model)
        evaluate_model(model, x_test, y_test, run_id=run_id)
        print(f"Model trained and saved (MLflow run {run_id}).")

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
