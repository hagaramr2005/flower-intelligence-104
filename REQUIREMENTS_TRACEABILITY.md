# Requirements traceability

The section numbers match the instructor PDF. NB01–NB12 refer to the numbered Jupyter notebooks.

| PDF section | Requirement | Implementation | Evidence | Verification |
| --- | --- | --- | --- | --- |
| Cover | Team of five to seven with one TA and department | Report cover administrative fields | Manual | Administrative confirmation pending |
| 1–2 | 104-class classification and controlled CNN, VLM and ensemble comparisons | src/models/cnn.py, src/evaluation, NB03–10 | full/final_comparison.csv | Verified |
| 3 | Obtain data, format, dimensions, official labels and counts | src/data/prepare.py, NB01 | data/manifests/dataset_summary.json and provenance.json | Verified |
| 3 | Image loader, examples, distribution | src/data/prepare.py, src/visualization/figures.py, NB01 | dataset_sample_grid.png and dataset_class_distribution.png | Verified |
| 3 | Seed, stratification, 80/20 split, independent test, consistent mapping | src/data/prepare.py, NB02 | split_indices.json and three manifests | Verified |
| 3 | Resize, normalize and restrict random augmentation to training | src/data/tensors.py, NB02–06 | tests/test_project.py and train registry | Verified |
| 4–5 | Custom 104-class CNN from scratch, augmentation and hyperparameters | src/models/cnn.py, NB03, NB08 | custom_noaug; custom_aug; custom_lr; custom_wd | Verified |
| 4–5 | ImageNet VGG, ResNet and GoogLeNet heads, frozen and fine-tuned stages | src/models/cnn.py, NB04–06 | each *_frozen; *_fine; *_lr; *_wd | Verified |
| 4–5 | Image-capable Qwen-VL basic and constrained zero-shot validation prompts | src/inference/qwen.py, NB07 | qwen_prompt_selection.json, raw response CSVs | Verified |
| 5 | Two learning rates and second hyperparameter for each CNN | src/experiments/registry.py, NB08 | registry.json and per-run histories | Verified |
| 5 | Losses, accuracy, training time and every epoch checkpoint | src/training/engine.py, NB03–08 | experiments/histories and checkpoints | Verified |
| 6 | Six systems on untouched test set, accuracy, macro F1 and latency | src/evaluation/benchmark.py, NB10 | selection.json, predictions and final_comparison.csv | Verified |
| 6 | Qwen invalids count as incorrect and invalid rate is reported | src/evaluation/metrics.py, NB07, NB10 | test Qwen metrics and confusion invalid column | Verified |
| 6 | Confusion matrices and class pairs | src/visualization/figures.py, NB11 | full and focused plots and pair tables | Verified |
| 6 | Curves, augmentation, transfer and ablation comparison | src/visualization/figures.py, NB03–09 | cnn_loss_curves.png and comparison charts | Verified |
| 6 | Qwen performance and hardware costs | src/inference/qwen.py, NB07, NB10 | qwen_config.json and benchmark metrics | Verified |
| 6 | Correct and incorrect images, actual and predicted labels, failure analysis | src/visualization/figures.py, NB11 | examples and report | Verified |
| 7 | Executed notebooks, checkpoints, Qwen identifier, logs and figures | notebooks, checkpoints, experiments, results | 12 notebooks, scores, weights and evidence | Verified |
| 7 | Technical PDF report | src/experiments/report.py | reports/Flower_Intelligence_104_Report.pdf | Verified |
