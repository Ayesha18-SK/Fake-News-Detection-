"""
main.py
Entry point — runs the full fake news detection pipeline.
"""

from data_loader import load_all
from preprocessor import preprocess
from train import train_and_evaluate
from predict import predict


def main():
    # 1. Load data
    train_df, val_df, test_df = load_all()

    # 2. Preprocess
    train_df = preprocess(train_df)
    val_df   = preprocess(val_df)
    test_df  = preprocess(test_df)

    # 3. Train & evaluate
    best_model, best_name = train_and_evaluate(train_df, val_df, test_df)

    # 4. Demo predictions
    print("\n" + "=" * 60)
    print("DEMO PREDICTIONS")
    print("=" * 60)

    sample_texts = [
        "Scientists confirm climate change is causing record temperatures worldwide.",
        "The president secretly signed a bill to give all citizens free money.",
        "Vaccines have been proven safe and effective by thousands of studies.",
        "Drinking bleach cures all diseases according to top doctors.",
    ]

    predict(best_model, sample_texts)


if __name__ == "__main__":
    main()