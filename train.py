"""
train.py
Trains and evaluates all models, returns the best one.
"""

from sklearn.metrics import accuracy_score, classification_report
from model import build_pipeline, get_models


def train_and_evaluate(train_df, val_df, test_df):
    X_train, y_train = train_df["text"], train_df["binary_label"]
    X_val,   y_val   = val_df["text"],   val_df["binary_label"]
    X_test,  y_test  = test_df["text"],  test_df["binary_label"]

    print("=" * 60)
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"Label distribution (train):\n{y_train.value_counts()}\n")
    print("=" * 60)

    results = {}

    for name, clf in get_models().items():
        print(f"\n── {name} ──")
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)

        val_preds  = pipeline.predict(X_val)
        test_preds = pipeline.predict(X_test)

        val_acc  = accuracy_score(y_val, val_preds)
        test_acc = accuracy_score(y_test, test_preds)

        print(f"  Val  Accuracy : {val_acc:.4f}")
        print(f"  Test Accuracy : {test_acc:.4f}")
        print("\n  Test Classification Report:")
        print(classification_report(y_test, test_preds, target_names=["fake", "real"]))

        results[name] = {
            "pipeline": pipeline,
            "val_acc":  val_acc,
            "test_acc": test_acc
        }

    # ── Summary Table ──
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'Val Acc':>10} {'Test Acc':>10}")
    print("-" * 45)
    for name, r in sorted(results.items(), key=lambda x: -x[1]["test_acc"]):
        print(f"{name:<25} {r['val_acc']:>10.4f} {r['test_acc']:>10.4f}")

    best_name = max(results, key=lambda x: results[x]["test_acc"])
    best_pipeline = results[best_name]["pipeline"]
    print(f"\n✓ Best Model: {best_name} (Test Acc: {results[best_name]['test_acc']:.4f})")

    return best_pipeline, best_name