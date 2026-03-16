"""
predict.py
Runs predictions on new text using a trained pipeline.
"""


def predict(pipeline, texts):
    preds = pipeline.predict(texts)

    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        probs   = pipeline.predict_proba(texts)
        classes = list(pipeline.classes_)
        for text, pred, prob in zip(texts, preds, probs):
            fake_prob = prob[classes.index("fake")]
            real_prob = prob[classes.index("real")]
            print(f"\nText: {text[:80]}...")
            print(f"  Prediction : {pred.upper()}")
            print(f"  Fake prob  : {fake_prob:.3f} | Real prob: {real_prob:.3f}")
    else:
        for text, pred in zip(texts, preds):
            print(f"\nText: {text[:80]}...")
            print(f"  Prediction : {pred.upper()}")