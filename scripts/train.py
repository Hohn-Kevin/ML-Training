from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from utils import (
    evaluate_model,
    load_documents,
    print_top_features,
)


# ==========================================================
# Projektpfade
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAINING_DIR = PROJECT_DIR / "training"
MODEL_FILE = PROJECT_DIR / "models" / "document_classifier.joblib"


# ==========================================================
# Trainingsdaten einlesen
# ==========================================================

texts, labels = load_documents(TRAINING_DIR)


print("Geladene Dokumente:", len(texts))
print("Erkannte Klassen:", sorted(set(labels)))


# ==========================================================
# Trainings- und Testdaten aufteilen
# ==========================================================

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

print("Trainingsdokumente:", len(train_texts))
print("Testdokumente:", len(test_texts))


# ==========================================================
# Texte in Zahlen umwandeln
# ==========================================================

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

print("Anzahl Merkmale:", len(vectorizer.get_feature_names_out()))
print("Trainingsmatrix:", X_train.shape)


# ==========================================================
# Modell trainieren
# ==========================================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42,
)

model.fit(X_train, train_labels)

print("Klassen:", model.classes_)
print("Benötigte Iterationen:", model.n_iter_)


# ==========================================================
# Modell auswerten
# ==========================================================

evaluate_model(
    model,
    X_test,
    test_labels,
)


# ==========================================================
# Wichtigste Merkmale je Klasse anzeigen
# ==========================================================

print_top_features(
    vectorizer,
    model,
    top_n=20,
)


# ==========================================================
# Vectorizer und Modell speichern
# ==========================================================

MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "vectorizer": vectorizer,
        "model": model,
    },
    MODEL_FILE,
)

print()
print("Modell gespeichert unter:")
print(MODEL_FILE)