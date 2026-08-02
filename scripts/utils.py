from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================================
# Definiere Funktion Dokumente Laden
# ==========================================================

def load_documents(training_dir: Path) -> tuple[list[str], list[str]]:
    """
    Liest alle TXT-Dateien aus den Klassenordnern ein.

    Der Name des jeweiligen Unterordners wird als Label verwendet.
    """

    texts: list[str] = []
    labels: list[str] = []

    for class_directory in sorted(training_dir.iterdir()):
        if not class_directory.is_dir():
            continue

        for text_file in sorted(class_directory.glob("*.txt")):
            text = text_file.read_text(encoding="utf-8").strip()

            if not text:
                continue

            texts.append(text)
            labels.append(class_directory.name)

    return texts, labels

# ==========================================================
# Definiere Funktion Gewichte je Klasse printen
# ==========================================================

def print_top_features(
    vectorizer,
    model,
    top_n: int = 20,
) -> None:
    """
    Gibt die wichtigsten positiven Merkmale je Klasse aus.
    """

    feature_names = vectorizer.get_feature_names_out()

    for class_index, class_name in enumerate(model.classes_):
        class_weights = model.coef_[class_index]

        weights = list(zip(feature_names, class_weights))
        weights.sort(
            key=lambda entry: entry[1],
            reverse=True,
        )

        print()
        print("Wichtigste Merkmale für:", class_name)
        print("-" * 40)

        for feature_name, weight in weights[:top_n]:
            print(f"{feature_name:<25} {weight:.3f}")

# ==========================================================
# Definiere Funktion Modell evaluation
# ==========================================================

def evaluate_model(
    model,
    X_test,
    test_labels,
) -> None:
    predictions = model.predict(X_test)

    accuracy = accuracy_score(test_labels, predictions)
    matrix = confusion_matrix(
        test_labels,
        predictions,
        labels=model.classes_,
    )

    print()
    print(f"Genauigkeit: {accuracy:.2%}")

    print()
    print("Reihenfolge der Klassen:")
    print(model.classes_)

    print()
    print("Confusion Matrix:")
    print(matrix)