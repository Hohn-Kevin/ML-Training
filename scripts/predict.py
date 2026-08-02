from pathlib import Path
import sys

import joblib


# ==========================================================
# Projektpfade
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_DIR / "models" / "document_classifier.joblib"


# ==========================================================
# Dateipfad aus der Konsole lesen
# ==========================================================

if len(sys.argv) != 2:
    print("Verwendung:")
    print('python predict.py "Pfad\\zur\\Datei.txt"')
    sys.exit(1)

input_file = Path(sys.argv[1]).resolve()


# ==========================================================
# Eingabedatei prüfen
# ==========================================================

if not input_file.exists():
    print("Fehler: Die Datei wurde nicht gefunden:")
    print(input_file)
    sys.exit(1)

if not input_file.is_file():
    print("Fehler: Der angegebene Pfad ist keine Datei:")
    print(input_file)
    sys.exit(1)

if input_file.suffix.lower() != ".txt":
    print("Fehler: Aktuell werden nur TXT-Dateien unterstützt.")
    sys.exit(1)


# ==========================================================
# Gespeichertes Modell laden
# ==========================================================

if not MODEL_FILE.exists():
    print("Fehler: Das trainierte Modell wurde nicht gefunden:")
    print(MODEL_FILE)
    print("Führe zuerst train.py aus.")
    sys.exit(1)

saved_data = joblib.load(MODEL_FILE)

vectorizer = saved_data["vectorizer"]
model = saved_data["model"]


# ==========================================================
# Dokument einlesen und klassifizieren
# ==========================================================

text = input_file.read_text(encoding="utf-8").strip()

if not text:
    print("Fehler: Die Datei enthält keinen Text.")
    sys.exit(1)

text_vector = vectorizer.transform([text])

prediction = model.predict(text_vector)[0]
probabilities = model.predict_proba(text_vector)[0]


# ==========================================================
# Ergebnis ausgeben
# ==========================================================

print()
print("Datei:", input_file.name)
print("Pfad:", input_file)
print("Vorhersage:", prediction)

print()
print("Wahrscheinlichkeiten:")
print("-" * 35)

for class_name, probability in zip(
    model.classes_,
    probabilities,
):
    print(f"{class_name:<15} {probability:.2%}")