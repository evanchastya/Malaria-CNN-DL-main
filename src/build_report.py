"""Build docs/Malaria_Progress_Report_Group7.docx from results/ (FishDx report structure).

Usage: python src/build_report.py
"""
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
FIG = RES / "figures"
REPO = "https://github.com/andrewemmanuelyohanson31-ship-it/Malaria-CNN-DL"
from report_text import TEXT  # noqa: E402  (report prose lives in src/report_text.py)

ORDER = ["baseline", "e1_cnn_lr3e-4", "e2_resnet50", "e3_mobilenetv3", "e4_effb0", "e5_backbone_lr3e-5"]
LABEL = {"baseline": "Baseline: Custom CNN, lr 1e-3", "e1_cnn_lr3e-4": "E1: Custom CNN, lr 3e-4",
         "e2_resnet50": "E2: ResNet50", "e3_mobilenetv3": "E3: MobileNetV3-Large", "e4_effb0": "E4: EfficientNet-B0",
         "e5_backbone_lr3e-5": "E5: EfficientNet-B0, backbone lr 3e-5"}
runs = {n: json.loads((RES / f"{n}.json").read_text()) for n in ORDER if (RES / f"{n}.json").exists()}
data = json.loads((RES / "data_summary.json").read_text())

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(1)

# page numbers in the footer, like the template
fp = doc.sections[0].footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    if tag:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
    r._r.append(el)


def para(text="", bold=False, italic=False, size=None, align=None, indent=True):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.left_indent = Inches(0.25)
    if align == "j" or align is None:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "c":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(p, text, bold, italic, size)
    return p


def _runs(p, text, bold=False, italic=False, size=None):
    # **bold** inline markup
    for i, chunk in enumerate(text.split("**")):
        if chunk:
            r = p.add_run(chunk); r.bold = bold or i % 2 == 1; r.italic = italic
            if size:
                r.font.size = Pt(size)


def heading(text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.bold = True; r.font.size = Pt(13 if level == 1 else 12)
    r.font.color.rgb = RGBColor(0, 0, 0)


def bullets(items, numbered=False):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        p.paragraph_format.left_indent = Inches(0.5); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _runs(p, it)


def shade(cell, hex_fill="EFEFEF"):
    tc = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_fill); tc.append(sh)


def table(header, rows, widths=None, size=10, center_cols=()):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in zip(t.rows[0].cells, header):
        c.text = ""; _runs(c.paragraphs[0], h, bold=True, size=size); shade(c)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for j, (c, v) in enumerate(zip(cells, row)):
            c.text = ""; _runs(c.paragraphs[0], str(v), size=size)
            if j in center_cols:
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def figure(path, caption, width=6.3):
    if not Path(path).exists():
        return
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(path), width=Inches(width))
    p.paragraph_format.keep_with_next = True  # keep the caption on the same page as its figure
    para(caption, italic=True, size=10, align="c", indent=False)


f3 = lambda v: f"{v:.3f}"
f4 = lambda v: f"{v:.4f}"

# ---------------- title ----------------
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = t.add_run(TEXT["title"]); r.bold = True; r.font.size = Pt(20)
p = doc.add_paragraph(); p.add_run("Code and notebook: ")
r = p.add_run(REPO); r.font.color.rgb = RGBColor(0x11, 0x55, 0xCC); r.underline = True

# ---------------- 1 ----------------
heading("1. Group Members")
table(["No.", "Full name", "Student ID"], [[i + 1, n, sid] for i, (n, sid) in enumerate(TEXT["members"])],
      widths=[0.5, 2.6, 1.6], size=11, center_cols=(0, 1, 2))

# ---------------- 2 ----------------
heading("2. Problem Summary")
para(TEXT["problem_intro"])
bullets(TEXT["problem_bullets"])
para(TEXT["problem_why_dl"])

# ---------------- 3 ----------------
heading("3. Dataset and Data Preparation")
heading("3.1 Dataset", 2)
table(["Item", "Description"], TEXT["dataset_table"], widths=[1.5, 4.9], size=10)

heading("3.2 Class distribution", 2)
cc = data["class_counts"]; ppc = data["patients_per_class"]; tot = data["images_used"]
table(["Class", "Images", "Share", "Patients with cells of this class"],
      [["Parasitized", f"{cc['Parasitized']:,}", f"{cc['Parasitized'] / tot:.1%}", ppc["Parasitized"]],
       ["Uninfected", f"{cc['Uninfected']:,}", f"{cc['Uninfected'] / tot:.1%}", ppc["Uninfected"]],
       ["Total", f"{tot:,}", "100%", f"{data['patients']} (distinct)"]],
      widths=[1.6, 1.0, 0.9, 2.6], size=10, center_cols=(1, 2, 3))
figure(FIG / "class_distribution.png", TEXT["fig1_caption"], 6.0)

heading("3.3 Data quality, bias and limitations", 2)
bullets(TEXT["quality_bullets"])

heading("3.4 Preprocessing and why", 2)
table(["Step", "What we do", "Why"], TEXT["preprocessing_table"], widths=[1.3, 2.6, 2.6], size=10)

heading("3.5 Train / validation / test split", 2)
para(TEXT["split_text"])
sp = data["splits"]
table(["Split", "Images", "Share", "Patients", "Parasitized", "Uninfected"],
      [[n, f"{sp[n]['images']:,}", f"{sp[n]['images'] / tot:.1%}", sp[n]["patients"], f"{sp[n]['Parasitized']:,}",
        f"{sp[n]['Uninfected']:,}"] for n in ("train", "val", "test")] +
      [["Total", f"{tot:,}", "100%", data["patients"], f"{cc['Parasitized']:,}", f"{cc['Uninfected']:,}"]],
      widths=[0.9, 1.0, 0.8, 1.0, 1.2, 1.2], size=10, center_cols=(0, 1, 2, 3, 4, 5))
para(TEXT["split_note"])

# ---------------- 4 ----------------
heading("4. Model Construction")
heading("4.1 Architectures", 2)
para(TEXT["arch_intro"])
prm = {n: runs[n]["params_total"] / 1e6 for n in runs}
arch_rows = []
for row in TEXT["arch_table"]:
    key = row[-1]
    arch_rows.append(row[:-1] + [f"{prm[key]:.2f} M" if key in prm else "-"])
table(["Model", "Role", "Key components", "Params"], arch_rows, widths=[1.2, 1.1, 3.4, 0.8], size=10)
para(TEXT["arch_why_baseline"])

heading("4.2 Pretrained models and how we fine-tune them", 2)
bullets(TEXT["pretrained_bullets"])
heading("4.3 Training configuration", 2)
table(["Item", "Setting", "Why"], TEXT["config_table"], widths=[1.2, 2.4, 2.9], size=10)
para(TEXT["config_note"])

# ---------------- 5 ----------------
heading("5. Experiment Plan")
para(TEXT["plan_intro"])
table(["ID", "Variable changed", "Reference", "Why", "Status"], TEXT["plan_table"],
      widths=[0.7, 2.0, 0.9, 2.3, 0.7], size=10, center_cols=(0, 2, 4))
para(TEXT["plan_fixed"])

# ---------------- 6 ----------------
heading("6. Initial Results")
para(TEXT["results_intro"])
heading("6.1 Results table", 2)
rows = []
for n, r in runs.items():
    t_ = r["test"]; v = r["val"]
    rows.append([LABEL[n], f3(t_["accuracy"]), f3(t_["precision"]), f3(t_["recall"]), f3(t_["f1"]),
                 f4(t_["roc_auc"]), f4(v["roc_auc"])])
table(["Run", "Accuracy", "Precision", "Recall (paras.)", "F1", "ROC-AUC", "Val ROC-AUC"], rows,
      widths=[1.9, 0.75, 0.75, 0.8, 0.65, 0.75, 0.8], size=9, center_cols=(1, 2, 3, 4, 5, 6))
rows = []
for n, r in runs.items():
    rows.append([LABEL[n], f"{r['params_total'] / 1e6:.2f}", f"{r['params_trainable_stage2'] / 1e6:.2f}",
                 f"{r['size_mb']:.1f}", f"{r['train_time_s'] / 60:.1f}", f"{r['epochs_run']} / {r['best_epoch']}",
                 f"{r['cpu_latency_ms']:.1f}"])
table(["Run", "Params (M)", "Trainable (M)", "Size (MB)", "Train time (min)", "Epochs run / best",
       "CPU latency (ms / image)"], rows, widths=[1.9, 0.7, 0.8, 0.7, 0.8, 0.8, 0.9], size=9,
      center_cols=(1, 2, 3, 4, 5, 6))
para(TEXT["results_table_note"])

heading("6.2 Training curves", 2)
para(TEXT["curves_intro"])
for n in runs:
    figure(FIG / f"curves_{n}.png", f"Figure {list(runs).index(n) + 2}. {LABEL[n]}.", 6.3)

heading("6.3 Confusion matrices (test set)", 2)
figure(FIG / "confusion_matrices.png", TEXT["cm_caption"], 6.0)

heading("6.4 Model comparison, trade-offs and error analysis", 2)
figure(FIG / "tradeoff.png", TEXT["tradeoff_caption"], 5.0)
for ptxt in TEXT["comparison_paras"]:
    para(ptxt)
figure(FIG / "errors.png", TEXT["errors_caption"], 5.2)
para(TEXT["errors_text"])

heading("6.5 Analysis", 2)
para(TEXT["analysis_intro"])
bullets(TEXT["analysis_runs"])
para(TEXT["analysis_interpretation"])
para(TEXT["analysis_effect_intro"])
bullets(TEXT["analysis_effects"])
para(TEXT["analysis_summary"])

# ---------------- 7 ----------------
heading("7. Next Steps")
para(TEXT["next_intro"])
bullets(TEXT["next_steps"], numbered=True)

# ---------------- 8 ----------------
heading("8. AI Usage Log")
table(["AI tool", "Purpose", "Project component", "How the output was checked"], TEXT["ai_log"],
      widths=[0.8, 1.8, 1.5, 2.4], size=10)

heading("References")
for ref in TEXT["references"]:
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _runs(p, ref, size=11)

out = ROOT / "docs" / "Malaria_Progress_Report_Group7.docx"
doc.save(out)
print("wrote", out)
