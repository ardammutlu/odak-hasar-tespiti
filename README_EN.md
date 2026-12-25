# ODAK: building damage, its uncertainty and road risk after a disaster

[Türkçe ve ayrıntılı sürüm: README.md](README.md)

ODAK takes a satellite image from before and one from after a disaster and shows:

1. **Damage map.** A lightweight Siamese student (MobileNetV2 encoder, 0.68 M parameters, 0.43 GMAC per pass) grades every building pixel as intact, damaged or destroyed.
2. **Uncertainty.** Ten MC Dropout passes, each with a different view of the tile, give the predictive entropy and the mutual information. The app outlines the 20% of the buildings with the most uncertain grades; an expert should check these first.
3. **Road risk.** Destroyed buildings get a 12.5 m debris buffer, which is intersected with OpenStreetMap roads. Roads that are covered by more than 25% are marked as high risk. Buffer and threshold were calibrated on road closures that experts mapped after the earthquakes of 6 February 2023.
4. **Estimated accuracy of the map.** The mean probability that the network gives to its own decisions shows, without any damage label, how accurate the map is. In the test disasters of xBD it differed from the measured accuracy by 2 points on average (`event_selfcheck.py`), but by 12 points in 12 disasters that the network had never seen. Do not rely on it alone after a new disaster. The app warns when it falls below 80%.
5. **Correction with field reports.** Enter the true condition of a few randomly chosen buildings (for example 25). The map is recalibrated with these reports within milliseconds; the network is not trained again. In 12 disasters that the network had never seen, the share of correctly graded buildings rose from 72% to 80% on average, and the error of the network's own accuracy estimate fell from 12 to 4 points (`field_reports.py`).
6. **Safe route.** The shortest route and a route that avoids high-risk roads, between two points clicked on the map.
7. **Phone version.** The same network is prepared for the browser of a phone (ONNX, onnxruntime-web); no image leaves the device. The page was tested in a desktop browser. The speed on a real phone has not been measured yet; the speed test on the page is meant for that.

## Results on the complete official xBD test split

933 image pairs, ten disasters, three classes; mean ± standard deviation over the training seeds. All models use the same inference rule (10 MC passes, 100 for the teacher; class-prior correction). Common recipe: trained again with the recipe of the proposed student.

<!-- tablo -->
| Model | Parameters (M) | GMAC / pass | Weighted F1 | Macro F1 | Building F1 | Official xView2 score |
|---|---|---|---|---|---|---|
| BayeSiamMTL, re-implementation (100 passes) | 4.05 | 6.05 | 56.9 ± 1.4 | 44.3 ± 1.8 | 77.2 ± 1.0 | – |
| BayeSiamMTL, common recipe (100 passes) | 4.05 | 6.05 | 64.1 ± 0.4 | 55.6 ± 0.6 | 79.8 ± 0.4 | 51.1 ± 0.4 |
| Fast-SCNN (CE) | 1.24 | 0.43 | 66.6 ± 0.9 | 60.4 ± 0.9 | 75.2 ± 0.9 | – |
| Fast-SCNN + KD | 1.24 | 0.43 | 54.9 ± 0.2 | 41.5 ± 0.4 | 74.4 ± 0.7 | – |
| Fast-SCNN + CORAL | 1.24 | 0.43 | 60.6 ± 1.1 | 50.9 ± 1.7 | 74.1 ± 1.4 | – |
| Fast-SCNN + KD + CORAL | 1.24 | 0.43 | 56.4 ± 0.3 | 43.7 ± 0.9 | 75.7 ± 0.1 | – |
| Fast-SCNN, common recipe | 1.24 | 0.43 | 67.0 ± 0.2 | 60.6 ± 0.3 | 75.2 ± 0.1 | 60.0 ± 0.7 |
| FC-Siam-conc | 1.55 | 4.15 | 41.7 ± 1.0 | 26.1 ± 4.0 | 56.2 ± 1.1 | 31.4 ± 0.9 |
| TinyCD | 0.29 | 0.83 | 72.7 ± 0.4 | 68.1 ± 0.4 | 80.6 ± 0.4 | 68.6 ± 0.1 |
| Proposed student, from scratch | 0.68 | 0.43 | 70.7 ± 0.4 | 65.2 ± 0.5 | 78.7 ± 0.3 | 64.8 ± 0.3 |
| **Proposed student** | 0.68 | 0.43 | 77.3 ± 0.0 | 72.8 ± 0.2 | 83.6 ± 0.1 | 72.9 ± 0.3 |
| Proposed student, 3 networks | 2.05 | 0.43 | 77.4 | 73.1 | 83.8 | 73.1 |
| Proposed + KD | 0.68 | 0.43 | 77.2 ± 0.0 | 72.9 ± 0.1 | 83.7 ± 0.0 | 73.0 ± 0.2 |
| Proposed + CORAL | 0.68 | 0.43 | 76.3 ± 0.1 | 71.5 ± 0.1 | 84.0 ± 0.1 | 71.4 ± 0.2 |
| Proposed + KD + CORAL | 0.68 | 0.43 | 76.7 ± 0.1 | 71.8 ± 0.0 | 84.2 ± 0.0 | 72.1 ± 0.4 |
| ConvNeXt-Tiny (teacher) | 30.19 | 6.80 | 80.2 ± 0.0 | 76.0 ± 0.2 | 86.4 ± 0.0 | 75.8 ± 0.1 |
<!-- /tablo -->

The correction does not suit the first training of the teacher or the students trained with KD or CORAL; the paper also gives the results without it. It helps on xBD, but on 12 disasters that the network had never seen it lowered the weighted and the macro F1 by 3 points on average. For a new disaster, prefer the output without it until field reports arrive (it can be switched off in the app). The official score uses the four original grades of the same predictions, with decision weights chosen on the validation split. Files: `results/dergi/`.

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions, tested with Python 3.12
python self_test.py                      # optional, 1 minute: weights, scores, road rule and phone network
streamlit run app.py
```

Open http://localhost:8501/?lang=en, or choose *English* in the sidebar. Trained weights, three xBD example scenes and their road networks are included, so the demo works without training and without a data download.

On a phone in the same network:

```bash
python -m http.server 8502 --directory mobile
```

Open `http://<computer-IP>:8502/?lang=en`. The page loads onnxruntime-web from a CDN. *Speed test* measures one pass and ten passes without an image.

## Reproduce the experiments

Everything runs in one Google Colab notebook, [`colab/ODAK_dergi.ipynb`](https://colab.research.google.com/github/ardammutlu/odak-hasar-tespiti/blob/main/colab/ODAK_dergi.ipynb). It stores its progress on Google Drive and continues after an interruption. The same steps on the command line:

```bash
# data: xBD (https://xview2.org) with the folders train/ and test/
python prepare_xbd.py --xbd <xBD> --out data/xbd_prep  --train-splits train --val-mode region
python prepare_xbd.py --xbd <xBD> --out data/xbd_prep4 --train-splits train --val-mode region --classes 4

# step 1: BayeSiamMTL re-implementation and four Fast-SCNN students
for s in 11 22 33; do python run_seed.py --seed $s --store sonuc; done

# step 2: training recipe (validation split only), then the proposed student, its ablations, two published baselines, a strong teacher,
#         and the first student and the Bayesian teacher trained again with this recipe ("common recipe" in the table)
python run_v2.py --seed 11 --store sonuc --tune
for s in 11 22 33; do
  python run_v2.py --seed $s --store sonuc --retest
  python run_v2.py --seed $s --store sonuc --targets <xBD>/test/targets
done
python run_v2.py --seed 11 --store sonuc --targets <xBD>/test/targets --ensemble 11 22 33

# statistics: seeds, cluster bootstrap over test regions, paired differences, official xView2 score
python journal_stats.py --dir sonuc/results_v2
python xview2_stats.py --dir sonuc/results_v2

# self-check without labels: does the mean confidence predict the accuracy on an event?
python event_selfcheck.py --dirs test=sonuc/results_v2 gorulmemis=sonuc/results_v2_unseen --out sonuc/results_v2/selfcheck.json
```

**Two ways of counting the xView2 score.** In the official count, a building pixel that the network has missed is an error of its grade (`x2_dec`). The public code of MambaBDA judges the grades at all building pixels, including the missed ones, which gives higher values (`x2t_dec`). `evaluate_full.py --targets` writes both. Published MambaBDA scores should only be compared with the second count.

| Experiment | Command |
|---|---|
| 12 disasters that are not in xBD (EBD, 14.5 GB): the same 300 random pairs per event for every model | `prepare_ebd.py`, `run_v2.py --unseen`, `unseen_stats.py` |
| Accuracy and damage totals of an event estimated without labels | `event_selfcheck.py` |
| Map of a new disaster corrected with 10 to 100 field reports | `field_reports.py` |
| Adaptation to a new disaster without labels | `evaluate_full.py --adapt 0.5`, `evaluate_buildings.py --adapt 0.5`, `fold_stats.py` |
| Training with more disasters, two folds | `prepare_folds.py`, `colab/kat.sh`, `fold_stats.py` |
| All new-disaster experiments in one command | `colab/yeni_afet.sh` |
| Road rule (with expert damage maps) against 163 real closures | `evaluate_roads.py` (data included in `data/roads/`) |
| Road rule against models that learn from the closures | `compare_road_rules.py` |
| 2023 earthquakes, from image to road risk | `prepare_event.py`, `evaluate_event.py` |
| Speed and number of passes | `measure_speed.py`, `evaluate_passes.py` |
| Figures, tables and numbers of the paper | `plot_journal.py`, `plot_examples.py`, `plot_roads.py`, `make_paper.py` |

<!-- kat -->
With six more disasters in the training data (`prepare_folds.py`, three seeds), the weighted F1 on disasters that neither network has seen rises from 55.0% to 63.6% on average and the building F1 from 78.1% to 84.0%; the weighted F1 rises in 11 of the 12 disasters. With 25 field reports, 84.1% of the buildings get the correct grade (79.9% with the network trained on xBD alone). The recall of destroyed buildings, however, falls from 32.7% to 27.2% on average.
<!-- /kat -->

The code of BayeSiamMTL (Hertel et al., 2025, [doi:10.1016/j.jag.2025.104759](https://doi.org/10.1016/j.jag.2025.104759)) is not public. `odak/teacher.py` is our re-implementation from the paper; the Turkish README lists every detail that the paper leaves open. Comments in the code are in Turkish.

## Weights

| File | Model |
|---|---|
| `checkpoints/student_v2.pt` | Proposed student (first of the three seeds in the paper); default of the app |
| `checkpoints/prior.json` | Class shares of the training split for the class-prior correction |
| `checkpoints/teacher.pt`, `checkpoints/s*.pt`, `checkpoints/student.pt` | Models of the earlier course project |
| `mobile/student.onnx`, `mobile/student.json` | Proposed student for the phone page |

## Data sources and licences

- **xBD (xView2)**, https://xview2.org: CC BY-NC-SA 4.0. The Palu and Santa Rosa example scenes come from its test split.
- **Copernicus EMS EMSR648** (building damage and road closures): © European Union, Copernicus Emergency Management Service.
- **OpenStreetMap** (roads and building footprints): © OpenStreetMap contributors, ODbL.
- **Maxar Open Data Program** (images of the 2023 earthquakes): © Maxar Technologies, CC BY-NC 4.0. Only two crops of 625 × 625 m (Kahramanmaraş and Malatya) are included as example scenes; `prepare_event.py` downloads the full images.
- **EBD** (Wang et al., 2025), https://doi.org/10.6084/m9.figshare.25285009: not included, downloaded by `prepare_ebd.py`. Its page states no licence, so networks trained with it (`prepare_folds.py`) are not shared.
- **Trained weights** (`checkpoints/`, `mobile/student.onnx`): trained on xBD. In line with its terms they are for non-commercial use only.

## Team

Arda Mutluşahinoğlu, Elif Yaren Talaz, Kübra Kurban, Büşra Hilal Uysal. Department of Computer Engineering, Sakarya University of Applied Sciences.
