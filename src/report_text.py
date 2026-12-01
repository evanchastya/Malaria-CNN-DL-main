"""Prose for the Week-9 progress report. Numbers quoted here come from results/*.json (single seed 42)."""

TEXT = {
    "title": "Comparative Analysis of CNN Architectures for Malaria Parasite Detection in Thin Blood Smear Cell Images",
    # TODO: fill in student IDs before submitting
    "members": [("Braven Arya Dewantra", "[Student ID]"), ("Evan Chastya Pahan", "[Student ID]")],

    "problem_intro": "Our system tells whether a single red blood cell from a thin blood smear is infected by the "
                     "malaria parasite (Plasmodium) from one image, so a microscopist gets a fast second opinion "
                     "instead of judging and counting every cell by hand.",
    "problem_bullets": [
        "**Target users:** microscopists and laboratory technicians in clinics and district laboratories that screen "
        "blood smears for malaria, especially where trained experts are scarce, and medical or biology students who "
        "are learning to recognise infected cells.",
        "**Problem:** malaria is diagnosed by examining stained blood smears under a microscope and counting "
        "parasitized and uninfected cells. The accuracy of this work depends on smear quality and on the examiner's "
        "expertise, and manual counting is slow and tiring when many slides must be checked (Rajaraman et al., 2018). "
        "A missed infected cell can mean a missed diagnosis, and a false alarm can mean unnecessary treatment.",
        "**How the model helps:** a CNN classifies each segmented cell image as Parasitized or Uninfected with a "
        "confidence value, and the planned web app shows a Grad-CAM heatmap (Selvaraju et al., 2017) of the region "
        "behind the decision. It is a screening aid that supports the microscopist, not a replacement for a clinical "
        "diagnosis.",
    ],
    "problem_why_dl": "Deep learning fits because the visual signs of infection (small ring forms, stained chromatin "
                      "dots, larger parasite stages) vary in size, position, colour and stain intensity between "
                      "slides, which makes hand-crafted shape, colour and texture features brittle. A CNN learns these "
                      "features directly from pixels (Poostchi et al., 2018; Rajaraman et al., 2018), and transfer "
                      "learning lets us reuse general visual features learned on ImageNet (Yosinski et al., 2014). "
                      "For screening, recall on the Parasitized class matters most, because a false negative is a "
                      "missed infected cell; ROC-AUC tells us how well a model separates the two classes at every "
                      "threshold.",

    "dataset_table": [
        ["Source", "NIH malaria cell images (Rajaraman et al., 2018), Lister Hill National Center for Biomedical "
                   "Communications, U.S. National Library of Medicine. Downloaded from "
                   "data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip (337 MiB); the same data is in the "
                   "TensorFlow Datasets catalog as \"malaria\"."],
        ["Access", "Public dataset for research; we cite Rajaraman et al. (2018) as the dataset authors ask."],
        ["Data type / size", "27,558 RGB PNG images of single segmented red blood cells; median 130×130 px "
                             "(width 46–394 px, height 40–385 px)."],
        ["Labels (2 classes)", "Parasitized, Uninfected. Annotated by an expert slide reader (Rajaraman et al., "
                               "2018), not confirmed by a lab test."],
        ["Capture", "Giemsa-stained thin blood smears from 150 P. falciparum-infected and 50 healthy patients, "
                    "photographed through a microscope with a smartphone camera in Bangladesh; cells were segmented "
                    "automatically (Rajaraman et al., 2018)."],
        ["Structure", "cell_images / {Parasitized, Uninfected} / C<n>…_cell_<k>.png. The C<n> prefix of the file "
                      "name identifies the patient (slide), which lets us split by patient."],
    ],
    "fig1_caption": "Figure 1. Images per split and class (left) and patients per split (right). The classes are "
                    "exactly balanced overall (13,779 each).",
    "quality_bullets": [
        "**Audit:** we opened every file (PIL verify) and hashed it (MD5). There are no corrupted files, no "
        "byte-identical duplicates and no duplicates with conflicting labels; the two Thumbs.db system files in the "
        "archive are ignored. All 27,558 images are used in every experiment.",
        "**Make-up:** 200 patients. Images per patient: min 65, median 85.5, max 702. Uninfected cells come from all "
        "200 patients and parasitized cells from 150, which matches the 150 infected and 50 healthy patients reported "
        "by the dataset authors and confirms that the C<n> prefix is the patient.",
        "**Patient correlation:** cells from one slide share stain colour, lighting and camera settings. A per-image "
        "random split would put near-identical cells of the same patient in both training and test sets and inflate "
        "the scores (leakage; Kaufman et al., 2012). Because the file names identify the patient, we split by patient, "
        "as the proposal intended.",
        "**Balance:** the classes are exactly balanced overall. Because whole patients go to one split, the share of "
        "parasitized cells differs slightly between splits (train 50.6%, validation 47.8%, test 49.2%). Accuracy is "
        "therefore meaningful, but we also report precision, recall and ROC-AUC.",
        "**Image size:** cells range from 40 to 394 px. Resizing everything to 128×128 upsamples the smallest cells "
        "and slightly distorts non-square crops.",
        "**Narrow domain:** one hospital, one stain (Giemsa), one smartphone-microscope set-up, P. falciparum only, "
        "and cells that are already segmented. The model does not find cells in a whole-slide photo and may not "
        "generalise to other species, stains or cameras; the app must say this.",
        "**Label provenance:** one expert reader and no lab confirmation, so some label noise is likely (for example "
        "stain debris or a platelet lying on an uninfected cell looks like a parasite). Our error analysis (Section "
        "6.4) finds examples of this.",
        "**Ethics:** the images are anonymous cell crops with no personal data. The main risk is over-trust in a "
        "screening tool, which we address with a confidence display, a low-confidence warning and a disclaimer.",
    ],
    "preprocessing_table": [
        ["Audit and cleaning", "Open every file, MD5-hash it, drop corrupted files and byte-identical duplicates, "
                               "check that folder labels are consistent", "Bad or duplicated images would silently "
                               "distort training, and a duplicate across splits would leak"],
        ["Resize + caching", "Convert to RGB, resize once to 128×128 (bilinear) and store all images as one uint8 "
                             "array (1.35 GB)", "128 px is the proposal's input size and keeps parasite detail (the "
                             "median cell is 130 px) at about a third of the compute of 224 px. The cache removes PNG "
                             "decoding from every epoch"],
        ["Normalisation", "Scale to [0, 1], then ImageNet mean/std per channel", "Required by the pretrained "
                          "weights; also stabilises the from-scratch CNN"],
        ["Augmentation (train only)", "Per sample on the GPU: horizontal and vertical flip (p = 0.5 each), rotation "
                                      "±15°, brightness ±10%, per-channel colour ±5%", "Cells have no fixed "
                                      "orientation, and staining and lighting differ between slides (Shorten & "
                                      "Khoshgoftaar, 2019). The background is black, so the zero padding after "
                                      "rotation looks natural. Validation and test images are not augmented"],
        ["Splitting", "Patient-grouped, class-stratified 70/15/15 split", "Prevents cells of one patient from "
                      "appearing in two splits"],
    ],
    "split_text": "We use StratifiedGroupKFold from scikit-learn (Pedregosa et al., 2011) with 20 folds, shuffling, "
                  "seed 42, groups = patient ID and stratification by class. Folds 0–13 form the training set, folds "
                  "14–16 the validation set and folds 17–19 the test set, about 70/15/15 as in the proposal. The "
                  "validation set is used for early stopping and model selection; the test set is used only to report "
                  "the numbers in Section 6. Every scenario uses this same split, and the code asserts that no patient "
                  "appears in two partitions.",
    "split_note": "Because whole patients are assigned to a split and a patient contributes between 65 and 702 cells, "
                  "the image counts differ slightly from the 19,290 / 4,134 / 4,134 in the proposal, which assumed a "
                  "per-image split.",

    "arch_intro": "All models take a 3×128×128 normalised RGB image and output 2 logits (softmax gives the "
                  "probability of Parasitized). Parameter counts include the new 2-class head.",
    "arch_table": [
        ["Custom CNN", "Baseline, E1", "4 × [Conv3×3 – BatchNorm – ReLU – MaxPool 2×2] (32-64-128-256 filters) → "
                                       "global average pooling → Linear(256→128) – ReLU – Dropout(0.3) – "
                                       "Linear(128→2). From scratch, PyTorch default initialisation", "baseline"],
        ["ResNet50", "E2", "Bottleneck residual blocks y = F(x) + x in 4 stages (He et al., 2016), global average "
                           "pooling, fc(2048→2)", "e2_resnet50"],
        ["MobileNetV3-Large", "E3 (deployment candidate)", "Inverted residual blocks with depthwise convolutions, "
                                                           "squeeze-and-excitation and h-swish, found by architecture "
                                                           "search for mobile latency (Howard et al., 2019); "
                                                           "classifier 960→1280→2", "e3_mobilenetv3"],
        ["EfficientNet-B0", "E4, E5", "MBConv blocks with squeeze-and-excitation, depth, width and resolution scaled "
                                      "together (Tan & Le, 2019), Dropout(0.2) + Linear(1280→2)", "e4_effb0"],
    ],
    "arch_why_baseline": "**Why a custom CNN as baseline:** a small from-scratch CNN with BatchNorm (Ioffe & Szegedy, "
                         "2015) and global average pooling instead of large fully connected layers (Lin et al., 2014) "
                         "has few parameters, trains in minutes and shows what a simple network can reach without "
                         "pretraining. It is the reference for judging whether the much larger pretrained networks "
                         "are worth their cost.",
    "pretrained_bullets": [
        "**Source weights:** torchvision ImageNet-1k weights (ResNet50 IMAGENET1K_V2, MobileNetV3-Large "
        "IMAGENET1K_V2, EfficientNet-B0 IMAGENET1K_V1), trained for 1,000-class classification on about 1.28 M photos "
        "of everyday objects (Deng et al., 2009; Russakovsky et al., 2015). None of them has seen microscopy images.",
        "**Strategy (two-stage partial fine-tuning, as in the proposal):** the last layer is replaced by a new 2-class "
        "head. Stage 1 (epochs 1–2): the backbone is frozen and only the head trains, lr 1e-3. Stage 2 (epochs 3–10): "
        "the deeper backbone layers are unfrozen with lr 1e-4 (3e-5 in E5) and the head continues with lr 1e-4.",
        "**Layers trained in stage 2:** ResNet50: layer4 + fc (14.97 M of 23.51 M parameters). MobileNetV3-Large: "
        "features[12:] (the last four inverted-residual blocks and the final 1×1 convolution) + classifier (3.80 M of "
        "4.20 M). EfficientNet-B0: features[6:] (MBConv stages 6–7 and the head convolution) + classifier (3.16 M of "
        "4.01 M). All earlier layers stay frozen.",
        "**Why partial:** early layers learn generic edge and colour detectors that transfer well, while later layers "
        "are specific to the source task (Yosinski et al., 2014). Training the head first keeps the large gradients "
        "of a random head from damaging the pretrained features, and keeping the early layers frozen limits "
        "overfitting and memory use on our 4 GB GPU.",
        "**Limitations:** ImageNet photos are very different from stained cells; at 128 px (instead of the native "
        "224 px) the last feature maps are only 4×4; and BatchNorm statistics in frozen layers are still updated "
        "during training, which we did not disable.",
    ],
    "config_table": [
        ["Loss", "Cross-entropy (2 logits)", "Standard for single-label classification; the classes are balanced, "
                                             "so no class weights"],
        ["Optimizer", "AdamW, weight decay 1e-4", "Adaptive step sizes with decoupled weight decay (Loshchilov & "
                                                  "Hutter, 2019), same for every model as in the proposal. AdamW vs. "
                                                  "SGD is planned as E7"],
        ["Learning rate", "Custom CNN: 1e-3 (baseline), 3e-4 (E1). Pretrained: head 1e-3 in stage 1; head 1e-4 and "
                          "backbone 1e-4 in stage 2 (3e-5 in E5)", "1e-3 is Adam's usual default; fine-tuning needs "
                          "a smaller step to keep the pretrained features. The two values per model come from the "
                          "proposal and are tested in E1 and E5"],
        ["Batch size", "32", "About 612 updates per epoch; fits ResNet50 in fp32 on a 4 GB GPU. Batch size is "
                             "planned as E6"],
        ["Epochs", "Custom CNN max 20; pretrained max 10 (2 frozen + up to 8 fine-tuning). Early stopping with "
                   "patience 3 on validation loss, best weights restored", "From the proposal; stops training once "
                   "the validation loss stops improving"],
        ["Model selection", "Lowest validation loss", "The test set is never used for a decision"],
        ["Precision, seed", "fp32, seed 42", "We measured fp16 autocast to be 2–3× slower than fp32 on our GTX "
                                             "1650 (one training step of ResNet50: 666 ms vs. 234 ms), so the mixed "
                                             "precision planned for a Colab T4 is switched off"],
        ["Framework, hardware", "PyTorch 2.14 + torchvision (Paszke et al., 2019), NVIDIA GeForce GTX 1650 4 GB "
                                "laptop GPU", "Standard framework with a pretrained-model zoo; we trained locally "
                                "instead of on Colab"],
    ],
    "config_note": "Image size, batch size, optimizer and epochs follow the proposal so all models are compared under "
                   "the same conditions. They are reasonable starting points, not tuned optima; E1 and E5–E8 test "
                   "how sensitive the results are to them.",

    "plan_intro": "Each scenario changes one variable relative to its reference run. All runs share the same "
                  "patient-level split, seed, image size, augmentation, early-stopping rule and model selection on "
                  "validation loss, so differences can be put down to the changed variable.",
    "plan_table": [
        ["Baseline", "Custom CNN from scratch, AdamW lr 1e-3, batch 32", "–", "Reference point", "Done"],
        ["E1", "Learning rate: 1e-3 → 3e-4", "Baseline", "The proposal tests two learning rates per model; a "
                                                         "smaller step may give a smoother, better minimum", "Done"],
        ["E2", "Architecture: custom CNN → ResNet50 (ImageNet, two-stage fine-tuning)", "Baseline", "Do deep "
               "pretrained residual features beat a small scratch CNN?", "Done"],
        ["E3", "Architecture: → MobileNetV3-Large", "Baseline", "Lightweight model for a browser app: accuracy vs. "
                                                                "latency", "Done"],
        ["E4", "Architecture: → EfficientNet-B0", "Baseline", "Good accuracy per FLOP (Tan & Le, 2019)", "Done"],
        ["E5", "Backbone learning rate: 1e-4 → 3e-5", "E4 (best pretrained by val. loss)", "The proposal's second "
                                                                                          "learning rate; fine-tuning "
                                                                                          "is sensitive to it", "Done"],
        ["E6", "Batch size: 32 → 16 / 64", "Best so far", "Noise vs. stability of the gradient", "Planned"],
        ["E7", "Optimizer: AdamW → SGD, momentum 0.9", "Best of E6", "Generalisation of adaptive methods vs. SGD",
         "Planned"],
        ["E8", "Early-stopping patience: 3 → 6", "Best of E7", "The noisy validation loss stopped the baseline "
                                                               "after 5 epochs; was that too early?", "Planned"],
    ],
    "plan_fixed": "**Fixed settings:** 128×128 input, ImageNet normalisation, the same augmentation for all runs, "
                  "AdamW (weight decay 1e-4), batch 32, cross-entropy, early stopping (patience 3) on validation loss, "
                  "seed 42. E2–E4 change the architecture together with what comes with a pretrained architecture "
                  "(ImageNet weights and the two-stage schedule), which is the model choice the proposal compares. "
                  "From E5 on we vary one hyperparameter of the chosen configuration at a time (greedy, one factor "
                  "at a time).",

    "results_intro": "All numbers are from our own runs with one seed (42), on the patient-level test set (4,018 "
                     "cells from 30 patients), trained on an NVIDIA GeForce GTX 1650 4 GB laptop GPU (PyTorch "
                     "2.14.1+cu126). Parasitized is the positive class, so recall is the share of infected cells "
                     "that were found. We ran the baseline and five scenarios (E1–E5).",
    "results_table_note": "Training time is wall-clock on the same GPU and includes validation after each epoch. "
                          "CPU latency is single-image (batch 1) fp32 inference on the laptop's CPU, averaged over 50 "
                          "runs; it varies by about ±20% between measurements (the same EfficientNet-B0 measured "
                          "30.2 ms in E4 and 25.2 ms in E5), and times from other machines are not comparable. Size "
                          "is the saved weights file. Trainable = parameters updated in the fine-tuning stage.",
    "curves_intro": "Each figure shows training and validation loss (left) and training accuracy, validation "
                    "accuracy and validation ROC-AUC (right) per epoch. The dotted line marks the epoch with the "
                    "lowest validation loss, whose weights we keep; shaded epochs are the frozen-backbone stage. "
                    "Training metrics are measured on augmented batches with dropout active, so they can lie below "
                    "the validation metrics.",
    "cm_caption": "Figure 8. Confusion matrices on the test set (4,018 cells: 2,043 uninfected, 1,975 parasitized). "
                  "The bottom-left cell of each matrix is the number of missed infected cells.",
    "tradeoff_caption": "Figure 9. Test ROC-AUC against CPU latency; marker size is proportional to the number of "
                        "parameters.",
    "comparison_paras": [
        "**Selected configuration:** E1 (custom CNN, lr 3e-4) has the lowest validation loss (0.089; next best E4 "
        "with 0.101), so it is our selected configuration so far. It also has the best test results: accuracy 0.972, "
        "recall 0.964, ROC-AUC 0.996, with 72 missed infected cells and 40 false alarms out of 4,018. We select on "
        "validation loss only, never on the test score.",
        "**The differences are small.** All six runs reach a test ROC-AUC between 0.991 and 0.996 and an accuracy "
        "between 0.959 and 0.972, as the proposal expected for this dataset. With 4,018 test cells, one standard "
        "error of an accuracy near 0.97 is about 0.003, and because the cells come from only 30 test patients the "
        "real uncertainty is larger. Differences below about one percentage point, which covers most of the "
        "architecture comparison, should not be over-read until we repeat runs with more seeds.",
        "**Deployment view:** the custom CNN is also by far the cheapest model: 0.42 M parameters, a 1.6 MB file and "
        "about 10 ms per image on CPU, against 23.5 M parameters, 90 MB and 48 ms for ResNet50. Among the pretrained "
        "models, EfficientNet-B0 had the best scores and MobileNetV3-Large the lowest latency (17 ms) with similar "
        "accuracy.",
    ],
    "errors_caption": "Figure 10. The eight most confident test mistakes of the selected model (E1). Title: true "
                      "label and predicted probability of Parasitized.",
    "errors_text": "**Error analysis (E1, test set):** 112 errors, 72 false negatives (missed infected cells) and 40 "
                   "false positives. Errors are concentrated: 24 of the 30 test patients have at least one error, but "
                   "the five worst patients account for 50 of the 112 (45%). 38 of the errors are made with high "
                   "confidence (p < 0.1 or p > 0.9). Looking at them (Figure 10), several cells labelled Parasitized "
                   "show no visible parasite, and several cells labelled Uninfected show a clearly stained dot or "
                   "debris. Part of the remaining error is therefore label noise or ambiguity rather than a model "
                   "failure, which also limits how much higher any model can score on this test set.",
    "analysis_intro": "**Training behaviour.** We compare training and validation accuracy at the selected epoch and "
                      "look at the validation loss after it. Both custom-CNN runs were stopped early; the pretrained runs "
                      "used all 10 epochs:",
    "analysis_runs": [
        "**Baseline (custom CNN, lr 1e-3):** stable, no overfitting (train 0.947 vs. validation 0.968 accuracy at the "
        "selected epoch 2). The validation loss bounced between 0.110 and 0.120, and with patience 3 training "
        "stopped after only 5 of 20 epochs while the training loss was still falling, so the baseline is slightly "
        "under-trained. Test accuracy 0.964, recall 0.951, ROC-AUC 0.991.",
        "**E1 (custom CNN, lr 3e-4):** stable. Training and validation loss fell together for 14 epochs (validation "
        "loss 0.120 → 0.089), and the train–validation accuracy gap stayed below zero (0.958 vs. 0.970). Test "
        "accuracy 0.972, recall 0.964, ROC-AUC 0.996.",
        "**E2 (ResNet50):** slight overfitting in stage 2. Training loss kept falling to 0.064 while validation loss "
        "rose from 0.103 (epoch 7) to 0.135 (epoch 10); the accuracy gap grew to +0.02 by epoch 10. During the frozen "
        "stage validation accuracy was only 0.93, so ImageNet features alone are not enough. Test ROC-AUC 0.995.",
        "**E3 (MobileNetV3-Large):** the same pattern as ResNet50 with a smaller gap (+0.007 at epoch 7). Test "
        "ROC-AUC 0.994.",
        "**E4 (EfficientNet-B0):** stable; training and validation accuracy matched at the selected epoch 9 (0.965 "
        "vs. 0.965). Its best epoch was 9 of 10, so a longer budget may still help. Test "
        "ROC-AUC 0.995.",
        "**E5 (EfficientNet-B0, backbone lr 3e-5):** underfitting within the budget: after 10 epochs training loss "
        "was 0.115 (E4: 0.091) and validation accuracy only 0.961. Test ROC-AUC 0.993.",
    ],
    "analysis_interpretation": "**Interpretation:** none of the runs overfits strongly. The pretrained networks fit "
                               "the training cells faster than the small CNN and begin to overfit after about 7 "
                               "epochs, which early stopping catches. The small custom CNN with dropout and "
                               "augmentation does not overfit at all; its limit was the optimisation (learning rate "
                               "and early stopping), not its capacity.",
    "analysis_effect_intro": "**Effect of the experiments** (change in test values against the reference, single "
                             "seed):",
    "analysis_effects": [
        "**E1, lr 1e-3 → 3e-4:** accuracy +0.008 (0.964 → 0.972), recall +0.012, ROC-AUC +0.005, missed infected "
        "cells 96 → 72 (−25%). The lower learning rate gave a smoother validation loss, so early stopping no longer "
        "fired after 5 epochs and the model trained for 17 epochs. This is the clearest effect we observed, about "
        "three standard errors of accuracy.",
        "**E2–E4, custom CNN → pretrained ResNet50 / MobileNetV3-Large / EfficientNet-B0:** accuracy +0.002 / +0.002 "
        "/ +0.006 and ROC-AUC +0.004 / +0.003 / +0.004 against the baseline, but all three are at or below E1. "
        "Pretraining does not give a clear gain on this task, while it costs 10–56 times more parameters and about 2–5 "
        "times the CPU latency.",
        "**E5, backbone lr 1e-4 → 3e-5 (EfficientNet-B0):** accuracy −0.011, recall −0.026 (missed cells 68 → 120), "
        "ROC-AUC −0.002. Too small a step for a 10-epoch budget; 1e-4 stays the fine-tuning learning rate.",
    ],
    "analysis_summary": "In short, the learning rate was the variable that mattered most in these first runs, for "
                        "the scratch CNN (E1) and for fine-tuning (E5). The architectures differ by less than one "
                        "percentage point, which is within what a single seed and 30 test patients can resolve, so "
                        "the architecture ranking is not yet conclusive.",

    "next_intro": "The baseline and five scenarios are done. Before the final submission we will finish the "
                  "experiments, check robustness, build the app and test it with users.",
    "next_steps": [
        "**Remaining experiments:** run E6 (batch size 16 / 64), E7 (SGD with momentum 0.9) and E8 (patience 6) on "
        "the selected configuration, and give each pretrained model the proposal's second learning rate where it is "
        "still missing. Then repeat the best configuration of each model with 3 seeds and report mean ± standard "
        "deviation, as the proposal planned, before choosing the final model.",
        "**Better evaluation:** report recall at a threshold chosen on the validation set for high sensitivity, and "
        "per-patient results, because errors are concentrated in a few patients.",
        "**Grad-CAM check:** produce Grad-CAM heatmaps for correct and wrong predictions to confirm that the model "
        "looks at the parasite and not at the cell border or background, and to support the label-noise finding.",
        "**Application (MVP):** a Gradio app on Hugging Face Spaces: upload a JPG/PNG cell image, get Parasitized / "
        "Uninfected with confidence and a Grad-CAM heatmap, an \"uncertain, check manually\" message below a "
        "confidence threshold, an error message for unsupported files and a \"screening aid, not a diagnosis\" "
        "disclaimer. The small custom CNN (1.6 MB, ~10 ms on CPU) is a strong candidate because it runs fast on a "
        "free CPU host.",
        "**User test:** 8–10 participants (students, and one or two with a biology or health background) follow the "
        "test scenarios from the proposal, including phone photos of cells shown on a screen, and rate the app with "
        "the System Usability Scale and 1–5 clarity questions.",
    ],

    "ai_log": [
        ["Claude (Claude Code)", "Plan the pipeline against the assignment and our proposal; write the data "
                                 "preparation, training and figure code", "src/prepare_data.py, src/train.py, "
                                 "src/make_figures.py, notebook", "Plan compared with the assignment brief and the "
                                 "proposal. The code was run on the real data on our GPU; the patient split is checked "
                                 "by an assertion that no patient is in two splits, the patient count (200, of which "
                                 "150 with parasitized cells) was checked against the dataset paper, and the model is "
                                 "chosen on validation loss only. A speed test showed fp16 was slower on our GPU, so "
                                 "we switched to fp32 and recorded why"],
        ["Claude (Claude Code)", "Draft the report text and layout following the course template", "This report",
         "Every number was checked against the result files in results/ (JSON per run, results_table.csv); the "
         "analysis wording was compared with the curves and confusion matrices, and references were checked against "
         "the original papers"],
    ],

    "references": [
        "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale "
        "hierarchical image database. 2009 IEEE Conference on Computer Vision and Pattern Recognition, 248–255. "
        "https://doi.org/10.1109/CVPR.2009.5206848",
        "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proceedings of "
        "the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. "
        "https://doi.org/10.1109/CVPR.2016.90",
        "Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, "
        "V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. Proceedings of the IEEE/CVF International "
        "Conference on Computer Vision (ICCV), 1314–1324. https://doi.org/10.1109/ICCV.2019.00140",
        "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing "
        "internal covariate shift. Proceedings of the 32nd International Conference on Machine Learning (ICML), "
        "448–456. https://doi.org/10.48550/arXiv.1502.03167",
        "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, "
        "detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 1–21. "
        "https://doi.org/10.1145/2382577.2382579",
        "Lin, M., Chen, Q., & Yan, S. (2014). Network in network. International Conference on Learning "
        "Representations (ICLR). https://doi.org/10.48550/arXiv.1312.4400",
        "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. 7th International Conference on "
        "Learning Representations (ICLR). https://arxiv.org/abs/1711.05101",
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., "
        "Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., "
        "Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning "
        "library. Advances in Neural Information Processing Systems 32. https://doi.org/10.48550/arXiv.1912.01703",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, "
        "P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & "
        "Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, "
        "2825–2830.",
        "Poostchi, M., Silamut, K., Maude, R. J., Jaeger, S., & Thoma, G. (2018). Image analysis and machine learning "
        "for detecting malaria. Translational Research, 194, 36–55. https://doi.org/10.1016/j.trsl.2017.12.004",
        "Rajaraman, S., Antani, S. K., Poostchi, M., Silamut, K., Hossain, M. A., Maude, R. J., Jaeger, S., & Thoma, "
        "G. R. (2018). Pre-trained convolutional neural networks as feature extractors toward improved malaria "
        "parasite detection in thin blood smear images. PeerJ, 6, e4568. https://doi.org/10.7717/peerj.4568",
        "Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., "
        "Bernstein, M., Berg, A. C., & Fei-Fei, L. (2015). ImageNet large scale visual recognition challenge. "
        "International Journal of Computer Vision, 115(3), 211–252. https://doi.org/10.1007/s11263-015-0816-y",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual "
        "explanations from deep networks via gradient-based localization. Proceedings of the IEEE International "
        "Conference on Computer Vision (ICCV), 618–626. https://doi.org/10.1109/ICCV.2017.74",
        "Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. Journal of "
        "Big Data, 6(1), 60. https://doi.org/10.1186/s40537-019-0197-0",
        "Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. "
        "Proceedings of the 36th International Conference on Machine Learning (ICML), 6105–6114.",
        "Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural "
        "networks? Advances in Neural Information Processing Systems 27, 3320–3328. "
        "https://doi.org/10.48550/arXiv.1411.1792",
    ],
}
