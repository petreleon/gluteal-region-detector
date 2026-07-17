# Raport de rulare

## Set de date

- 80 de fotografii distincte au fost descărcate din Unsplash, iar pagina și
  autorul fiecăreia sunt în `metadata/sources.json`.
- 51 de fotografii cu adulți văzuți din spate au fost alese manual din foaia
  de contact; lista selectată este `metadata/selected_rear_views.txt`.
- Dreptunghiurile au fost calculate cu un model pose, din umeri și șolduri,
  apoi salvate în `metadata/annotations.json`. Foaia de control a etichetelor
  se află în `metadata/labels_train.jpg`, `labels_val.jpg` și
  `labels_test.jpg`.
- Split fix, fără suprapunerea fotografiilor: 35 train, 8 validation, 8 test.

## Model şi antrenare

- Model: `YOLO26n`, 2.50 milioane de parametri înainte de fuziune.
- Antrenare: 30 epoci, 416 px, batch 4, AdamW, CPU Apple M4.
- Fișier rezultat: `model/best.pt` (5.1 MB).

## Test reţinut (8 fotografii nevăzute)

| Metrică | Valoare |
| --- | ---: |
| Precision | 0.9122 |
| Recall | 0.2500 |
| mAP@0.5 | 0.3383 |
| mAP@0.5:0.95 | 0.1143 |

Valorile sunt citite din `evaluation/test_metrics.json`, nu din setul de
antrenare. Predicțiile vizuale se află în `evaluation/test_predictions/` și în
`evaluation/test_predictions_sheet.jpg`: albastru este eticheta de referință,
galben este predicția modelului.

## Interpretare

Experimentul confirmă fluxul complet Python/OpenCV: model antrenat, model
salvat, inferență pe imagini distincte și dreptunghi desenat. Precizia pentru
detecțiile emise este bună, însă recall-ul este mic; setul de 35 de imagini de
antrenare este prea redus pentru utilizare generală. Pentru un model utilizabil
în practică sunt necesare câteva sute sau mii de fotografii diverse, cu
dreptunghiuri revizuite manual, inclusiv variații de lumină, distanță, haine şi
ocluzii.
