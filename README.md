# Gluteal Region Detector

Mini-model reproductibil cu Python, OpenCV și YOLO. El
detectează dreptunghiuri pentru regiunea gluteală a adulților îmbrăcați,
fotografiați din spate, în scene de mers sau alergare.

![Exemplu de detecție](evaluation/detect_image_demo.jpg)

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

## Ce conține

- `scripts/download_unsplash.py` descarcă imagini distincte cu adulți, din
  Unsplash, și păstrează pagina fotografiei, autorul și interogarea în
  `sources.json`. `scripts/import_coco128.py` și `download_commons.py` sunt
  alternative de sursă, păstrate pentru reproducere.
- `scripts/pseudolabel_and_split.py` folosește un model pose ca profesor:
  umerii și șoldurile devin un dreptunghi geometric. Creează un split fix
  train/validation/test și etichete YOLO.
- `scripts/train.py` fine-tunează `yolo26n.pt`, un detector compact, pe CPU.
- `scripts/evaluate_and_predict.py` evaluează exclusiv testul nevăzut și
  salvează imagini cu eticheta de referință (albastru) și predicția (galben).
- După rulare, `model/best.pt`, `evaluation/test_metrics.json` și
  `evaluation/test_predictions/` sunt livrabilele principale.

## Rezultate

Modelul a fost testat pe 8 fotografii care nu apar în train sau validation:

| Metrică | Valoare |
| --- | ---: |
| Precision | 0.9122 |
| Recall | 0.2500 |
| mAP@0.5 | 0.3383 |
| mAP@0.5:0.95 | 0.1143 |

În imaginea următoare, albastru este dreptunghiul de referință, iar galben
este predicția modelului:

![Predicții pe testul reținut](evaluation/test_predictions_sheet.jpg)

Detaliile experimentului se află în [REPORT.md](REPORT.md).

## Reproducere

Din rădăcina repository-ului, după activarea mediului virtual:

```bash
python scripts/download_unsplash.py \
  --output work/gluteal_detector_demo --limit 80

python scripts/pseudolabel_and_split.py \
  --input work/gluteal_detector_demo \
  --output work/gluteal_detector_demo/prepared \
  --selected-list metadata/selected_rear_views.txt

python scripts/train.py \
  --data work/gluteal_detector_demo/prepared/data.yaml \
  --project work/gluteal_detector_demo/training \
  --deliverable model --epochs 30

python scripts/evaluate_and_predict.py \
  --model model/best.pt \
  --data work/gluteal_detector_demo/prepared/data.yaml \
  --work-project work/gluteal_detector_demo/evaluation_work \
  --output evaluation
```

## Limitări importante

Setul este deliberat mic, iar etichetele sunt derivate din repere de postură;
nu sunt contururi anatomice și nu reprezintă validare medicală. Modelul este
doar un demo pentru cadre cu adulți, vedere din spate și corp suficient de
vizibil. Nu trebuie utilizat pentru profilare, identificare personală sau în
scenarii medicale/decizionale.

## Licență și surse

Codul repository-ului este publicat sub licența MIT. Fotografiile și celelalte
materiale provenite din terțe surse își păstrează licențele și drepturile
originale; autorii și paginile sursă sunt documentate în
`metadata/sources.json`.
