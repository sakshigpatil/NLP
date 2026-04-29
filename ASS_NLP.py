from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import re
import argparse
import joblib


def ensure_nltk_resources():
    resources = {
        'punkt': 'tokenizers/punkt',
        'stopwords': 'corpora/stopwords',
        'wordnet': 'corpora/wordnet',
        'punkt_tab': 'tokenizers/punkt_tab'
    }
    for name, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name)


def preprocess_stem(text, stop_words, stemmer):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    try:
        tokens = word_tokenize(text)
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


def preprocess_lemma(text, stop_words, lemmatizer):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    try:
        tokens = word_tokenize(text)
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preprocess_none(text):
    return text


def get_vectorizer(kind, max_features=5000, stop_words=None):
    if kind == 'bow':
        return CountVectorizer(max_features=max_features, stop_words=stop_words, lowercase=True, max_df=0.95, min_df=2)
    else:
        return TfidfVectorizer(max_features=max_features, stop_words=stop_words, lowercase=True, max_df=0.95, min_df=2)


def get_model(kind):
    if kind == 'nb':
        return MultinomialNB()
    else:
        return LogisticRegression(max_iter=1000)


def main(args):
    ensure_nltk_resources()
    categories = args.categories or ["alt.atheism", "soc.religion.christian", "comp.graphics", "sci.med"]
    dataset = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)
    X_text = dataset.data
    y = dataset.target

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_text, y, test_size=args.test_size, random_state=42)

    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    if args.preprocess == 'stem':
        X_train = [preprocess_stem(d, stop_words, stemmer) for d in X_train_raw]
        X_test = [preprocess_stem(d, stop_words, stemmer) for d in X_test_raw]
        vectorizer_stop = None
    elif args.preprocess == 'lemma':
        X_train = [preprocess_lemma(d, stop_words, lemmatizer) for d in X_train_raw]
        X_test = [preprocess_lemma(d, stop_words, lemmatizer) for d in X_test_raw]
        vectorizer_stop = None
    else:
        X_train = X_train_raw
        X_test = X_test_raw
        vectorizer_stop = 'english'

    vec = get_vectorizer(args.vectorizer, max_features=args.max_features, stop_words=vectorizer_stop)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)

    clf = get_model(args.model)
    clf.fit(X_train_vec, y_train)
    y_pred = clf.predict(X_test_vec)

    print(f"Model: {args.model} | Vectorizer: {args.vectorizer} | Preprocess: {args.preprocess}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    try:
        names = [dataset.target_names[i] for i in sorted(set(y))]
    except Exception:
        names = None
    print(classification_report(y_test, y_pred, target_names=dataset.target_names if names else None))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    if args.save:
        joblib.dump({'model': clf, 'vectorizer': vec}, args.save)
        print(f"Saved model+vectorizer to {args.save}")

    if args.plot_path:
        try:
            import os
            import matplotlib.pyplot as plt
            import seaborn as sns
            import numpy as np
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=dataset.target_names, yticklabels=dataset.target_names)
            plt.ylabel('True')
            plt.xlabel('Predicted')
            plt.title('Confusion Matrix')
            plt.tight_layout()
            # Ensure output directory exists
            out_dir = os.path.dirname(args.plot_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            plt.savefig(args.plot_path)
            plt.close()
            print(f"Saved confusion matrix plot to {args.plot_path}")
        except Exception as e:
            print('Could not save plot:', e)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='NLP preprocessing and text classification')
    p.add_argument('--preprocess', choices=['stem', 'lemma', 'none'], default='stem', help='Preprocessing: stem, lemma, or none')
    p.add_argument('--vectorizer', choices=['tfidf', 'bow'], default='tfidf', help='Vectorizer to use')
    p.add_argument('--model', choices=['lr', 'nb'], default='lr', help='Model: lr (LogisticRegression) or nb (MultinomialNB)')
    p.add_argument('--test-size', type=float, default=0.2, dest='test_size')
    p.add_argument('--max-features', type=int, default=5000, dest='max_features')
    p.add_argument('--save', type=str, default='', help='Path to save trained model and vectorizer (joblib)')
    p.add_argument('--plot-path', type=str, default='', help='Path to save confusion-matrix PNG')
    p.add_argument('--categories', nargs='*', help='Optional list of 20newsgroups categories to use')
    args = p.parse_args()
    main(args)