"""
model.py
Defines TF-IDF pipelines and available classifiers.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2
        )),
        ("clf", classifier)
    ])


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Naive Bayes":         MultinomialNB(alpha=0.1),
        "Linear SVM":          LinearSVC(max_iter=2000, C=1.0),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }