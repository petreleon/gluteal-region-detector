# Gluteal Region Detector

Mini-model reproductibil cu Python, OpenCV și YOLO26n. Detectează un
dreptunghi pentru regiunea gluteală a unui adult îmbrăcat, fotografiat din
spate, în special în scene de mers, alergare sau drumeție.

![Exemplu actualizat: detecția regiunii gluteale](evaluation/detect_image_demo.jpg)

## Ce s-a îmbunătățit

Modelul nou a fost antrenat cu 127 de imagini, față de 35 în versiunea
inițială. Comparația folosește exact aceleași 8 imagini de test:

| Metrică | Inițial | Nou | Diferență |
| --- | ---: | ---: | ---: |
| Precision | 0.9122 | **0.9452** | +0.0330 |
| Recall | 0.2500 | **0.6250** | +0.3750 |
| mAP@0.5 | 0.3383 | **0.7511** | +0.4128 |
| mAP@0.5:0.95 | 0.1143 | **0.5124** | +0.3981 |

Testul este mic, deci valorile trebuie interpretate ca rezultate ale acestui
demo, nu ca o garanție pentru imagini arbitrare.

### Predicții pe testul fix

În comparația de mai jos, albastru este dreptunghiul de referință, iar galben
este predicția modelului nou:

![Predicțiile modelului nou pe cele 8 imagini de test](evaluation/test_predictions_sheet.jpg)

## Pornire rapidă

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/detect_image.py \
  --model model/best.pt \
  --input persoana.jpg \
  --output detectie.jpg
```

Modelul rulează implicit la 640 px și desenează predicția cu încrederea cea
mai mare. Pentru mai mult recall poți coborî `--confidence` de la `0.20` la
`0.15`; pentru mai puține alarme false îl poți crește.

### Exemplu direct în Python/OpenCV

```python
import cv2
from ultralytics import YOLO

image = cv2.imread("persoana.jpg")
result = YOLO("model/best.pt").predict(
    image, imgsz=640, conf=0.20, iou=0.35, verbose=False
)[0]

if result.boxes is not None and len(result.boxes):
    scores = result.boxes.conf.cpu().numpy()
    box = result.boxes.xyxy.cpu().numpy()[scores.argmax()]
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 215, 255), 3)

cv2.imwrite("detectie.jpg", image)
```

## Ce conține repository-ul

- `model/best.pt`: modelul YOLO26n nou, gata de inferență.
- `scripts/detect_image.py`: inferență și desenarea dreptunghiului cu OpenCV.
- `scripts/download_unsplash.py`: descărcare pe mai multe pagini, excludere de
  duplicate și manifest cu sursa fiecărei fotografii.
- `scripts/make_contact_sheets.py`: foi numerotate pentru selecție manuală.
- `scripts/pseudolabel_and_split.py`: transformă reperele umeri/șolduri ale
  unui model pose într-o etichetă dreptunghiulară YOLO.
- `scripts/combine_datasets.py`: combină loturile, elimină suprapunerile și
  păstrează testul inițial neschimbat.
- `scripts/train.py`: antrenare la 640 px, cu early stopping.
- `scripts/evaluate_and_predict.py`: metrici pe test și imagini comparative.
- `metadata/`: surse, selecții, etichete și manifestul splitului.
- `evaluation/`: raport JSON, curbe și predicțiile finale.

## Reproducerea fluxului extins

După activarea mediului virtual:

```bash
python scripts/download_unsplash.py \
  --output work/base --limit 80

python scripts/download_unsplash.py \
  --output work/more --limit 180 --start-page 2 --pages 3 \
  --prefix more --exclude-sources work/base/sources.json

python scripts/pseudolabel_and_split.py \
  --input work/base --output work/base/prepared \
  --selected-list metadata/selected_rear_views.txt

python scripts/pseudolabel_and_split.py \
  --input work/more --output work/more/prepared \
  --selected-list metadata/selected_rear_views_more.txt

python scripts/combine_datasets.py \
  --baseline work/base/prepared \
  --extra work/more/prepared \
  --output work/combined

python scripts/train.py \
  --data work/combined/data.yaml \
  --project work/training \
  --deliverable model \
  --model yolo26n.pt \
  --epochs 60 --imgsz 640 --batch 8

python scripts/evaluate_and_predict.py \
  --model model/best.pt \
  --data work/combined/data.yaml \
  --work-project work/evaluation_runs \
  --output evaluation --imgsz 640
```

Rezultatele căutării Unsplash se pot schimba în timp; manifestele exacte
folosite pentru modelul publicat sunt în `metadata/sources.json` și
`metadata/sources_more.json`.

## Limitări importante

Etichetele sunt derivate din repere de postură, nu sunt contururi anatomice și
nu reprezintă validare medicală. Modelul este destinat doar cadrelor cu adulți
văzuți din spate și corp suficient de vizibil. Poate rata subiecți, poate
produce alarme false și nu a fost antrenat pentru copii, nuditate, profilare,
identificare personală sau decizii medicale.

## Licență și surse

Codul repository-ului este publicat sub licența MIT. Fotografiile și celelalte
materiale provenite din terțe surse își păstrează drepturile și licențele
originale; autorii și paginile sursă sunt documentate în `metadata/`.
