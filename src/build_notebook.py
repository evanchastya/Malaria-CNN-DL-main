"""Write notebooks/initial_experiments.ipynb (run it with nbconvert --execute to embed outputs)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("baseline", "--model cnn --lr 1e-3"),
    ("e1_cnn_lr3e-4", "--model cnn --lr 3e-4"),
    ("e2_resnet50", "--model resnet50 --lr 1e-4"),
    ("e3_mobilenetv3", "--model mobilenetv3 --lr 1e-4"),
    ("e4_effb0", "--model effb0 --lr 1e-4"),
    ("e5_backbone_lr3e-5", "--model effb0 --lr 3e-5"),
]

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Malaria parasite detection: initial experiments (Group 7)\n"
       "Comparative analysis of CNN architectures on the NIH malaria cell images. "
       "This notebook runs the whole pipeline: data audit and patient-level split, training of the baseline and "
       "the experiment scenarios, and the result figures. The heavy lifting lives in `src/` so the same code runs "
       "from the command line.\n\n"
       "Dataset: download `cell_images.zip` from https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip "
       "and unzip it into `data/`."),
    code("import os, json, subprocess, sys\nos.chdir('..') if os.path.basename(os.getcwd()) == 'notebooks' else None\n"
         "import pandas as pd\nfrom IPython.display import Image, display\nprint(os.getcwd())"),
    md("## 1. Data audit, patient-level split and 128x128 cache"),
    code("if not os.path.exists('data/cache_128.npz'):\n"
         "    subprocess.run([sys.executable, 'src/prepare_data.py'], check=True)\n"
         "print(json.dumps(json.load(open('results/data_summary.json')), indent=1))"),
    md("## 2. Training runs\nEach run is skipped when its result file already exists (the runs in the report were "
       "trained from the command line with exactly these arguments). Delete `results/<name>.json` to retrain."),
]
for name, args in RUNS:
    cells.append(code(
        f"name, args = {name!r}, {args!r}\n"
        "if not os.path.exists(f'results/{name}.json'):\n"
        "    subprocess.run([sys.executable, 'src/train.py', '--name', name, *args.split()], check=True)\n"
        "r = json.load(open(f'results/{name}.json'))\n"
        "print(name, r['config'])\n"
        "display(pd.DataFrame(r['history']).round(4))\n"
        "print('TEST', {k: round(v, 4) for k, v in r['test'].items() if k != 'confusion'})"))
cells += [
    md("## 3. Results table and figures"),
    code("subprocess.run([sys.executable, 'src/make_figures.py'], check=True)\n"
         "pd.read_csv('results/results_table.csv').round(4)"),
    code("for f in ['class_distribution', 'curves_baseline', 'curves_e1_cnn_lr3e-4', 'curves_e2_resnet50',\n"
         "          'curves_e3_mobilenetv3', 'curves_e4_effb0', 'curves_e5_backbone_lr3e-5', 'confusion_matrices', 'tradeoff', 'errors']:\n"
         "    if os.path.exists(f'results/figures/{f}.png'):\n"
         "        display(Image(f'results/figures/{f}.png', width=800))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "notebooks" / "initial_experiments.ipynb")
