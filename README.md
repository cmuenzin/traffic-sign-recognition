# Verkehrszeichenerkennung (GTSRB)

Zweistufige Pipeline für deutsche Verkehrszeichen, entstanden als Kursprojekt
im Bachelor (2025): YOLOv8 findet die Schilder im Bild, ein eigenes CNN ordnet
jedes gefundene Schild einer der 43 Klassen des
[German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/) zu.
Eine Streamlit-Oberfläche zeigt das Ergebnis direkt am Bild.

![Erkannte Schilder: Vorfahrtstraße und Tempo 70](docs/demo.jpg)

Ausschnitt einer Szene aus dem Testset des
[German Traffic Sign Detection Benchmark](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)
(Houben et al., IJCNN 2013), mit den Gewichten aus diesem Repo. Auf anderen
Szenen gibt es auch Fehlgriffe, etwa wenn ein Zusatzschild als eigenes
Verkehrszeichen klassifiziert wird.

## Ablauf

1. **Erkennung:** YOLOv8n, trainiert auf eine einzige Klasse „Schild“
   (`runs/detect/train4/weights/best.pt`).
2. **Ausschnitt:** Jede gefundene Box wird ausgeschnitten und auf 64 × 64
   Pixel skaliert.
3. **Klassifikation:** CNN mit drei Faltungsblöcken (Conv, BatchNorm, ReLU,
   MaxPool) und zwei Dense-Schichten mit Dropout (`models/gtsrb_cnn.pt`).

## Dateien

| Datei | Inhalt |
|---|---|
| `cnn_train.py` | Training des CNN: Augmentation, gewichtetes Sampling gegen ungleich verteilte Klassen, 20 Epochen |
| `evaluatingCNN.py` | Training und Auswertung mit Precision, Recall, F1 und ROC-AUC je Klasse |
| `detect_and_crop.py` | Pipeline aus Erkennung, Ausschnitt und Klassifikation, gibt ein annotiertes Bild zurück |
| `interface.py` | Streamlit-Oberfläche |
| `data.yaml` | Datensatz-Konfiguration für das YOLO-Training |
| `models/` | trainierte CNN-Gewichte, `V1` bis `V4` aus früheren Läufen |

## Ausführen

```bash
pip install -r requirements.txt
streamlit run interface.py
```

Ein eigenes Bild hochladen funktioniert direkt. Für das Training und den
Knopf „Zufallsbild laden“ erwartet der Code den GTSRB-Datensatz unter
`data/recognition/Train/<Klasse>/` und `data/recognition/Test/`. Der Datensatz
liegt nicht im Repo.
