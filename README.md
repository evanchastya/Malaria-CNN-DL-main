# Malaria Parasite Detection: Comparative Analysis of CNN Architectures

Deep Learning (COMP6826001) final project, Group 7. We classify single red blood cell images from thin blood smears as **Parasitized** or **Uninfected** and compare a small custom CNN trained from scratch (baseline) with three ImageNet-pretrained networks: ResNet50, MobileNetV3-Large and EfficientNet-B0.

- Progress report (Week 9, initial experiments): [`docs/Malaria_Progress_Report_Group7.docx`](docs/Malaria_Progress_Report_Group7.docx) and [`.pdf`](docs/Malaria_Progress_Report_Group7.pdf)
- Notebook with all outputs: [`notebooks/initial_experiments.ipynb`](notebooks/initial_experiments.ipynb)
- Results: [`results/results_table.csv`](results/results_table.csv), one JSON per run in `results/`, figures in `results/figures/`

## Dataset

NIH malaria cell images (Rajaraman et al., 2018): 27,558 PNG cell crops, 13,779 per class, from 200 patients.
Download `https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip` and unzip it into `data/` (so `data/cell_images/Parasitized` exists).

The split is **by patient** (the `C<n>` prefix of each file name): 70/15/15 with `StratifiedGroupKFold` (seed 42), so no patient's cells are in two splits. The code asserts this.

## Run

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use bin/activate elsewhere
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python src/prepare_data.py                              # audit, patient split, 128x128 cache
python src/train.py --name baseline --model cnn --lr 1e-3
python src/train.py --name e1_cnn_lr3e-4 --model cnn --lr 3e-4
python src/train.py --name e2_resnet50 --model resnet50 --lr 1e-4
python src/train.py --name e3_mobilenetv3 --model mobilenetv3 --lr 1e-4
python src/train.py --name e4_effb0 --model effb0 --lr 1e-4
python src/train.py --name e5_backbone_lr3e-5 --model effb0 --lr 3e-5
python src/make_figures.py                              # tables + figures
```

Or open the notebook, which runs the same steps.

## Layout

| Path | What |
|---|---|
| `src/prepare_data.py` | Integrity audit (corrupt files, MD5 duplicates), patient-level split, image cache |
| `src/train.py` | Models, GPU augmentation, two-stage fine-tuning, early stopping, metrics, latency |
| `src/make_figures.py` | Results table, learning curves, confusion matrices, trade-off plot, error examples |
| `src/build_report.py` | Builds the progress report (.docx) from the results |
| `notebooks/` | Executed notebook |
| `docs/` | Progress report |

The web app (Gradio, Grad-CAM) is planned for the final submission.
