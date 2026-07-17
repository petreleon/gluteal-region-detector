# Raport de rulare

## Set de date

- Au fost descărcate două loturi fără ID-uri Unsplash comune: 80 și 180 de
  candidați.
- Selecția manuală și filtrarea pose au produs 51, respectiv 106 exemple
  utilizabile, în total 157.
- Dreptunghiurile au fost calculate transparent din reperele umerilor și
  șoldurilor. Metadatele complete sunt în
  `metadata/annotations_combined.json`.
- Splitul final este 127 train, 22 validation și 8 test.
- Cele 8 imagini de test sunt identice, la nivel de fișier și etichetă, cu
  testul versiunii inițiale. ID-urile lor sunt fixate în
  `metadata/combined_manifest.json`.

## Model și antrenare

- Arhitectură: YOLO26n, aproximativ 2.5 milioane de parametri înainte de
  fuziune.
- Modelul inițial fusese antrenat 30 de epoci la 416 px pe 35 de imagini.
- Prima etapă de îmbunătățire a continuat antrenarea la 640 px pe setul
  inițial.
- Etapa finală a pornit din acel checkpoint și a folosit setul combinat:
  maximum 60 de epoci, batch 8, AdamW, CPU Apple M4 și patience 20.
- Early stopping a oprit rularea după 57 de epoci. Checkpoint-ul ales exclusiv
  pe validation este cel din epoca 37.
- Fișier rezultat: `model/best.pt`, 5.1 MB.

Pe validation, checkpoint-ul ales a obținut precision 1.000, recall 0.764,
mAP@0.5 0.873 și mAP@0.5:0.95 0.512 la 640 px.

## Test fix: 8 fotografii nevăzute

| Metrică | Model inițial | Model nou |
| --- | ---: | ---: |
| Precision | 0.9122 | **0.9452** |
| Recall | 0.2500 | **0.6250** |
| mAP@0.5 | 0.3383 | **0.7511** |
| mAP@0.5:0.95 | 0.1143 | **0.5124** |

Față de modelul inițial, recall-ul este de 2.5 ori mai mare, mAP@0.5 de 2.22
ori mai mare, iar mAP@0.5:0.95 de 4.48 ori mai mare. Pe Apple M4, evaluarea a
măsurat aproximativ 19.4 ms de inferență per imagine la 640 px.

Valorile sunt salvate în `evaluation/test_metrics.json`. În
`evaluation/test_predictions_sheet.jpg`, albastru este eticheta de referință,
iar galben este predicția modelului.

![Predicții finale pe testul fix](evaluation/test_predictions_sheet.jpg)

## Interpretare

Îmbunătățirea provine în principal din diversitatea mai mare a datelor și din
antrenarea la rezoluție mai mare. Modelul detectează acum 6 din cele 8 exemple
la pragul vizual de 0.20, față de comportamentul mult mai conservator al
versiunii inițiale.

Totuși, testul are numai 8 imagini, iar etichetele sunt pseudo-etichete
geometrice. Pentru utilizare generală sunt necesare sute sau mii de imagini
diverse, dreptunghiuri revizuite manual și un test extern, complet independent,
care să includă lumină, distanțe, haine, ocluzii și fundaluri mai variate.
