from dataclasses import dataclass
import os
from pathlib import Path
from xml.sax.saxutils import escape

from src.experiments.registry import DISPLAY, log_dir, output_dir, registry
from src.utils.io import ROOT, read_json


@dataclass
class Exhibit:
    kind: str
    value: object
    caption: str = ""


TITLE = "Comparative Evaluation of Convolutional Neural Networks and Vision-Language Models for Fine-Grained Flower Classification"
SOURCES = [
    ("Alexandria National University. Deep Learning Final Project and instructor dataset.", "https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing"),
    ("Kaggle. Petals to the Metal, Flower Classification on TPU.", "https://www.kaggle.com/competitions/flower-classification-with-tpus/data"),
    ("Simonyan and Zisserman. Very Deep Convolutional Networks for Large-Scale Image Recognition. 2014.", "https://arxiv.org/abs/1409.1556"),
    ("He, Zhang, Ren and Sun. Deep Residual Learning for Image Recognition. 2015.", "https://arxiv.org/abs/1512.03385"),
    ("Szegedy et al. Going Deeper with Convolutions. 2014.", "https://arxiv.org/abs/1409.4842"),
    ("Bai et al. Qwen2.5-VL Technical Report. 2025.", "https://arxiv.org/abs/2502.13923"),
    ("PyTorch. Torchvision model architecture and weight documentation.", "https://docs.pytorch.org/vision/stable/models.html"),
    ("Qwen. Qwen2.5-VL-3B-Instruct model card.", "https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct"),
    ("Ollama. Qwen2.5-VL image model and runtime metadata.", "https://ollama.com/library/qwen2.5vl:3b"),
    ("ggml-org. llama.cpp multimodal server options.", "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md"),
]


def artifacts(profile):
    result = output_dir(profile)
    figures = result / "figures"
    dataset = read_json(ROOT / "data" / "manifests" / "dataset_summary.json")
    final_path = result / "metrics" / "final_comparison.json"
    final = read_json(final_path) if final_path.exists() else []
    completed = profile == "full" and len(final) == 6 and all("macro_f1" in row for row in final)
    hist = log_dir(profile, "histories")
    histories = [read_json(path) for run in registry(profile) if (path := hist / f"{run.id}.json").exists()]
    shown = []

    def heading(name, prose=None):
        shown.append(Exhibit("heading", name))
        if prose:
            shown.append(Exhibit("paragraph", prose))

    def paragraph(prose):
        shown.append(Exhibit("paragraph", prose))

    def figure(path, caption):
        if path.is_file():
            shown.append(Exhibit("figure", path, caption))

    def table(header, rows):
        shown.append(Exhibit("table", [header, *rows]))

    heading("Abstract")
    if completed:
        champion = max(final, key=lambda row: row["macro_f1"])
        paragraph(f"Six systems classified {dataset['counts']['test']:,} supplied test images across 104 flower classes. "
                  f"{champion['model']} achieved the highest test macro F1 at {champion['macro_f1']:.2%} "
                  f"and test accuracy of {champion['accuracy']:.2%}. Model, prompt and voting decisions used development validation images exclusively.")
    else:
        paragraph("This interim report describes the verified instructor dataset, the experimental design and the measured artifacts available at generation. "
                  "The full six-system held-out comparison is pending.")
    heading("Introduction", "Fine-grained flower recognition requires distinguishing classes that can share visual characteristics. "
            "We compare convolutional models trained with labeled examples against a pretrained vision-language model prompted with images.")
    heading("Problem statement", "The task is single-label image classification into the 104 official flower classes from the instructor’s Petals to the Metal distribution [1, 2].")
    heading("Project objectives", "Measure the effects of augmentation, transfer learning, selected-layer fine-tuning, learning rate, weight decay and ensemble voting. "
            "Compare recognition quality, latency, and the resource demands of generative zero-shot inference.")
    heading("Dataset description")
    table(["Partition", "Images", "Role"], [
        ["Training", f"{dataset['counts']['train']:,}", "Parameter fitting"],
        ["Validation", f"{dataset['counts']['validation']:,}", "Configuration and checkpoint selection"],
        ["Test", f"{dataset['counts']['test']:,}", "Final held-out benchmark"],
    ])
    dimensions = ", ".join(sorted({name for values in dataset["dimensions"].values() for name in values}))
    paragraph(f"The local instructor archive supplies class-numbered PNG folders and an explicit Classes.txt mapping. "
              f"The verified images have dimensions {dimensions} pixels. The scan identified "
              f"{dataset['corrupt_images']} unreadable images and {dataset['missing_labels']} missing labels. "
              f"The supplied test set contains {dataset['test_internal_duplicate_count']} internal exact duplicate beyond the first occurrence. "
              "All readable official test images are retained.")
    heading("Exploratory data analysis",
            f"Training support ranges from {dataset['training_class_min']} to {dataset['training_class_max']} images per class "
            f"(a {dataset['training_imbalance_ratio']:.1f} to 1 ratio). Exact dimensions and per-class counts are recorded in the dataset summary.")
    figure(figures / "dataset_class_distribution.png", "Class support by partition. Horizontal labels are official class indices.")
    figure(figures / "dataset_sample_grid.png", "Representative images drawn from 16 official training classes.")
    heading("Data preparation",
            f"The split uses seed {dataset['seed']} and stratifies the cleaned development pool into 80% training and 20% validation. "
            f"{dataset['quarantined_training_images']} development rows were quarantined. Pixel hashes removed exact duplicates within the development pool and prevented exact train/test leakage. "
            "The class IDs, image IDs, split indices and exact-pixel hashes are preserved in the manifests.")
    paragraph("CNN inputs are converted to RGB, resized through the shared 160-pixel image cache, and resized to the registered operating size. "
              "Transfer CNNs use ImageNet normalization. The custom CNN scales each channel around 0.5. "
              "The augmentation condition draws bounded affine, flip and color changes independently per training image. Validation and test preprocessing are deterministic.")
    heading("Experimental methodology",
            "All CNNs use 104 logits, cross-entropy and AdamW. Each architecture has a prespecified learning-rate and weight-decay ablation. "
            "Validation macro F1 selects epochs and configurations, with validation accuracy breaking ties. Per-epoch snapshots support recovery and preserve observed learning curves.")
    heading("Custom CNN architecture",
            "Four convolutional blocks each use batch normalization, ReLU and max pooling. Width increases from 32 to 256 channels and the second convolution in each block uses four groups. "
            "Global pooling, dropout and a linear layer produce 104 scores from randomly initialized weights.")
    heading("VGG16 architecture",
            "VGG16 stacks small 3×3 convolutions in five blocks [3]. ImageNet convolutional weights are retained. "
            "Global average pooling and a dropout-plus-linear head replace the original dense stack, so the model avoids training or storing the original classifier. "
            "Fine-tuning adds the final convolution in block 5 to the trainable head.")
    heading("ResNet50 architecture",
            "Residual blocks learn corrections to identity or projected shortcuts, providing a direct route for activations and gradients through the network [4]. "
            "The ImageNet backbone uses bottleneck blocks. Fine-tuning updates the last bottleneck and the flower classifier.")
    heading("GoogLeNet architecture",
            "Inception modules concatenate parallel convolution and pooling branches, using 1×1 projections to control channel cost [5]. "
            "The setup loads official ImageNet weights, keeps the main classifier, and disables the two auxiliary classifiers. The final Inception module and the new head are fine-tuned.")
    heading("Qwen-VL zero-shot classification",
            "Qwen2.5-VL links a vision encoder with an autoregressive decoder [6, 8]. The basic prompt asks for a class name. "
            "The constrained prompt lists all 104 official names. Deterministic normalization handles case, whitespace and outer punctuation. "
            "Only complete normalized matches count, and unmatched text remains an invalid prediction.")
    qwen_path = result / "qwen_config.json"
    if qwen_path.exists():
        qwen = read_json(qwen_path)
        paragraph(f"The runtime used {qwen['model_id']} at revision {qwen['revision']} with "
                  f"{qwen.get('weight_quantization', qwen.get('dtype', 'the recorded runtime precision'))} weights. "
                  "The run records processor settings, raw responses and memory where observed.")
        if qwen.get("backend") == "llama_cpp":
            paragraph(f"The bundled CUDA llama.cpp runner used {qwen['image_min_tokens']} to {qwen['image_max_tokens']} visual tokens per image [9, 10]. "
                      "The two prompts and held-out evaluation used the same processor settings and weight blob.")
    heading("Transfer learning and fine-tuning",
            "Frozen-backbone stages train only the new classifier. Fine-tuning variants start from the same validation-selected frozen snapshot for that architecture. "
            "Earlier frozen normalization modules retain their pretrained running statistics. The detailed histories list every trainable tensor.")
    figure(figures / "transfer_learning_comparison.png", "Best validation macro F1 for the frozen and reference fine-tuning stages.")
    heading("Hyperparameter experiments")
    if histories:
        table(["Experiment", "LR", "WD", "Epochs", "Val. F1", "Seconds"], [
            [h["experiment"]["id"], f"{h['experiment']['learning_rate']:g}", f"{h['experiment']['weight_decay']:g}",
             str(len(h["epochs"])), f"{h['best']['validation_macro_f1']:.2%}", f"{h['training_seconds']:.1f}"] for h in histories
        ])
    else:
        paragraph("The registry defines controlled comparisons for learning rate, weight decay and augmentation. Measured CNN histories are pending.")
    figure(figures / "hyperparameter_comparison.png", "Controlled learning-rate and weight-decay comparisons.")
    figure(figures / "augmentation_comparison.png", "Custom CNN augmentation comparison on the fixed validation split.")
    heading("CNN ensemble methodology",
            "Hard voting combines the four top-label votes and breaks ties using average probability. Soft voting averages class-aligned probabilities. "
            "Weighted soft voting uses normalized validation macro F1 as model weights. The method is chosen on validation and recorded with its component checkpoints before the test benchmark.")
    figure(figures / "ensemble_methods.png", "Three voting methods compared on the validation split.")
    heading("Evaluation metrics",
            "Accuracy is the proportion of test labels predicted correctly. Macro F1 averages class-level F1 across all 104 classes. "
            "Invalid Qwen responses reduce recall for the actual class and are counted as incorrect. Latency uses warmed single-image inference, "
            "includes model preprocessing and prediction decoding, and excludes image file decoding. CUDA CNN timing is synchronized. Ensemble timing includes all four serial member calls plus vote fusion.")
    heading("Experimental results")
    if final:
        table(["System", "N", "Accuracy", "Macro F1", "Mean ms"], [
            [row["model"], str(row["images"]), f"{row['accuracy']:.2%}" if "accuracy" in row else "Unavailable",
             f"{row['macro_f1']:.2%}" if "macro_f1" in row else "Unavailable", f"{row['inference_ms']:.2f}"] for row in final
        ])
    else:
        paragraph("Held-out metrics are pending. The machine-readable comparison is generated from aligned prediction records after the validation lock.")
    prompt_path = result / "metrics" / "qwen_prompt_selection.json"
    if prompt_path.exists():
        prompts = read_json(prompt_path)
        table(["Prompt", "Accuracy", "Macro F1", "Invalid", "Mean ms"], [
            [key, f"{value['accuracy']:.2%}", f"{value['macro_f1']:.2%}", f"{value['invalid_rate']:.2%}", f"{value['inference_ms']:.2f}"]
            for key, value in prompts["validation"].items()
        ])
        paragraph(f"Prompt {prompts['prompt']} was selected on validation. The validation latency uses the recorded validation batch protocol.")
    figure(figures / "cnn_loss_curves.png", "Training curves use dashed lines, and validation curves use solid lines.")
    figure(figures / "cnn_accuracy_curves.png", "Accuracy over epochs within each training stage.")
    figure(figures / "final_macro_f1.png", "Held-out macro F1 across measured systems.")
    heading("Comparative analysis")
    ensemble = next((row for row in final if row["system"] == "ensemble" and "macro_f1" in row), None)
    individual = [row for row in final if row["system"] in ("custom_cnn", "vgg", "resnet", "googlenet") and "macro_f1" in row]
    if ensemble and len(individual) == 4:
        strongest = max(individual, key=lambda row: row["macro_f1"])
        difference = (ensemble["macro_f1"] - strongest["macro_f1"]) * 100
        paragraph(f"The strongest individual CNN by test macro F1 was {strongest['model']}. "
                  f"The ensemble minus that baseline measured {difference:+.2f} percentage points of macro F1 "
                  f"and {ensemble['inference_ms'] - strongest['inference_ms']:+.2f} ms per image.")
        figure(figures / "ensemble_vs_cnns.png", "Absolute changes relative to each constituent CNN.")
    else:
        paragraph("The held-out ensemble comparison is pending.")
    heading("Confusion matrices",
            "The accompanying results directory contains full matrices, machine-readable counts and focused panels for every measured system. "
            "The Qwen matrix adds an invalid prediction column.")
    heading("Error analysis")
    analyses = result / "error_analysis" / "observed_confusions.json"
    if analyses.exists():
        observed = read_json(analyses)
        for key, value in observed.items():
            if value["most_confused"]:
                pair = value["most_confused"][0]
                paragraph(f"{DISPLAY[key]} predicted {pair['predicted']} for {pair['count']} images labeled {pair['actual']}, its most frequent directed confusion.")
        bands = observed.get("ensemble", {}).get("training_support_bands", {})
        if len(bands) == 2:
            low, high = bands["at_or_below_median"], bands["above_median"]
            cutoff = observed["ensemble"]["training_support_cutoff"]
            paragraph(f"The ensemble’s mean class recall was {low['mean_class_recall']:.2%} for the {low['classes']} classes with training support "
                      f"at or below {cutoff:g} images and {high['mean_class_recall']:.2%} for the {high['classes']} classes above that cutoff. "
                      "This comparison describes an association between training support and recall. The two groups also contain different flower species.")
        reviewed = observed.get("ensemble", {}).get("visual_review", [])
        for group in reviewed:
            paragraph(group["observation"])
        if reviewed:
            review_count = sum(len(group["image_ids"]) for group in reviewed)
            figure(result / "error_analysis" / "ensemble_visual_review.png",
                   f"{review_count} reviewed ensemble errors. The supporting CSV records the image identifiers and the matching test predictions.")
        figure(result / "error_analysis" / "ensemble_incorrect.png", "Selected ensemble errors with true and predicted labels.")
        figure(result / "error_analysis" / "ensemble_correct.png", "Selected ensemble successes with true and predicted labels.")
        figure(result / "confusion_matrices" / "ensemble_focused_matrix.png", "Focused counts for frequent ensemble confusions.")
    else:
        paragraph("Class-level error counts and labeled examples are pending.")
    heading("Computational requirements",
            "CNN runs use the device detected by PyTorch with CUDA mixed precision where available. "
            "Serialized checkpoints contain model and optimizer state, precision state, seeds and observed metrics. "
            "The Qwen checkpoint uses 4-bit weights to fit a consumer GPU. The packaged hardware log records the measured execution environment.")
    paragraph("A warmed CUDA timing probe used fixed-shape synthetic tensors to choose memory layout before the measured full runs. "
              "Contiguous NCHW was faster for the custom CNN and GoogLeNet. VGG16 and ResNet50 used channels-last storage. "
              "The layout changes tensor storage order while preserving image dimensions and experiment settings.")
    hardware_path = log_dir(profile, "logs") / "hardware.json"
    if hardware_path.exists():
        h = read_json(hardware_path)
        memory = h["ram_bytes"] / 2**30
        paragraph(f"CNN training environment: {h['os']}, Python {h['python']}, PyTorch {h['torch']}, "
                  f"torchvision {h['torchvision']}, {memory:.1f} GiB RAM, and device {h.get('gpu', h['device'])}.")
    if final:
        table(["System", "Parameters", "Files MiB", "Fit sec.", "Mean ms"], [
            [row["model"], f"{row['parameters']:,}" if "parameters" in row else "Unreported",
             f"{row['model_bytes'] / 2**20:.0f}" if row.get("model_bytes") else "Unreported",
             f"{row['training_seconds']:.1f}" if "training_seconds" in row else "N/A",
             f"{row['inference_ms']:.2f}"] for row in final
        ])
        paragraph("The CNN file sizes include checkpoint optimizer state and any shared ImageNet base needed to restore the selected model. "
                  "Fit seconds reports the selected registered run. The frozen-stage timings for fine-tuned models appear in the experiment table.")
        vlm = next((row for row in final if row["system"] == "qwen"), {})
        if vlm:
            paragraph(f"Qwen returned invalid labels on {vlm['invalid_rate']:.2%} of test images. "
                      f"The measured accelerator memory was {vlm['gpu_memory_bytes'] / 2**20:.0f} MiB "
                      f"using {vlm['gpu_memory_measurement']}.")
    heading("Limitations",
            "Classes are unevenly represented. Exact-pixel matching cannot identify every near duplicate or related photo. "
            "Strict label matching may classify visually plausible synonyms as invalid. Single-device timing depends on GPU memory, precision, resolution and implementation.")
    heading("Conclusion")
    if completed and ensemble and individual:
        highest = max(individual, key=lambda row: row["macro_f1"])
        relationship = "higher than" if ensemble["macro_f1"] > highest["macro_f1"] else (
            "lower than" if ensemble["macro_f1"] < highest["macro_f1"] else "equal to")
        paragraph(f"The selected ensemble reached {ensemble['macro_f1']:.2%} held-out macro F1, {relationship} the strongest individual CNN at "
                  f"{highest['macro_f1']:.2%}. The reported latency and per-class results describe the trade-off.")
    else:
        paragraph("The verified splits and experiment registry are available. Comparative conclusions require the completed held-out benchmark.")
    heading("Future work",
            "Future experiments could test group-based near-duplicate detection, class-aware sampling and larger input resolutions while preserving the same held-out protocol.")
    heading("References")
    for i, (label, url) in enumerate(SOURCES, 1):
        shown.append(Exhibit("reference", (f"[{i}] {label}", url)))
    heading("Appendix",
            "The notebooks and Python commands reproduce dataset preparation, model training, validation selection, inference and figures. "
            "The requirements traceability matrix links the assignment to the supporting files and measured evidence.")
    return shown, completed


def build_report(profile="full"):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
    from PIL import Image

    elements, complete = artifacts(profile)
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    filename = "Flower_Intelligence_104_Report" if complete else f"Flower_Intelligence_104_{profile.capitalize()}_Progress_Report"
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    for attr in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, attr, Inches(1))
    for style in doc.styles:
        if style.type in (1, 2):
            style.font.name = "Times New Roman"
            style.font.color.rgb = RGBColor(0, 0, 0)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)
    for style, size in [("Title", 19), ("Heading 1", 15), ("Caption", 10)]:
        native = doc.styles[style]
        native.font.size = Pt(size)
        native.paragraph_format.keep_with_next = style != "Caption"
    border = doc.styles["Title"].element.find(".//" + qn("w:pBdr"))
    if border is not None:
        border.getparent().remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    cover = doc.add_paragraph("Alexandria National University")
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title = doc.add_paragraph(TITLE, "Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(72)
    for line in ["Deep Learning Final Project", "Due 19 December 2026",
                 "Team members and student IDs (administrative fields)",
                 "Teaching assistant and department (administrative fields)",
                 "Experimental report" if complete else "Progress report"]:
        p = doc.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    for exhibit in elements:
        if exhibit.kind == "heading":
            section_heading = doc.add_heading(exhibit.value, level=1)
            if complete and exhibit.value == "References":
                section_heading.paragraph_format.page_break_before = True
        elif exhibit.kind == "paragraph":
            doc.add_paragraph(exhibit.value)
        elif exhibit.kind == "reference":
            label, url = exhibit.value
            p = doc.add_paragraph(label + " ")
            from docx.opc.constants import RELATIONSHIP_TYPE as RT
            hyperlink = OxmlElement("w:hyperlink")
            hyperlink.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
            run = OxmlElement("w:r")
            label_element = OxmlElement("w:t")
            label_element.text = "Source"
            run.append(label_element)
            hyperlink.append(run)
            p._p.append(hyperlink)
        elif exhibit.kind == "table":
            table = doc.add_table(rows=0, cols=len(exhibit.value[0]))
            table.style = "Light Shading Accent 1"
            for index, row in enumerate(exhibit.value):
                native = table.add_row()
                properties = native._tr.get_or_add_trPr()
                properties.append(OxmlElement("w:cantSplit"))
                if index == 0:
                    properties.append(OxmlElement("w:tblHeader"))
                for col, value in enumerate(row):
                    cell = native.cells[col]
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(2)
                    if col > 0 and len(exhibit.value[0]) != 3:
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    run = p.add_run(str(value))
                    run.font.size = Pt(9.5)
                    run.bold = index == 0
                    if index == 0 or (len(exhibit.value) <= 7 and index < len(exhibit.value) - 1):
                        p.paragraph_format.keep_with_next = True
        elif exhibit.kind == "figure":
            with Image.open(exhibit.value) as image:
                width = min(6.45, 4.5 * image.width / image.height)
            doc.add_picture(str(exhibit.value), width=Inches(width))
            p = doc.paragraphs[-1]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            doc.add_paragraph(exhibit.caption, "Caption")
    doc.save(output / (filename + ".docx"))
    build_pdf(elements, output / (filename + ".pdf"), complete)
    return output / (filename + ".pdf")


def build_pdf(elements, file, complete):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font_paths = [
        (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", "times.ttf", "timesbd.ttf"),
        (Path("/usr/share/fonts/truetype/liberation2"), "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
    ]
    body_font, bold_font = "Times-Roman", "Times-Bold"
    for directory, regular, bold in font_paths:
        if (directory / regular).is_file() and (directory / bold).is_file():
            body_font, bold_font = "ReportRoman", "ReportBold"
            pdfmetrics.registerFont(TTFont(body_font, str(directory / regular)))
            pdfmetrics.registerFont(TTFont(bold_font, str(directory / bold)))
            break
    rules = getSampleStyleSheet()
    basic = ParagraphStyle("Academic", parent=rules["Normal"], fontName=body_font, fontSize=12, leading=14,
                           spaceAfter=7)
    heading = ParagraphStyle("Section", parent=basic, fontName=bold_font, fontSize=15, leading=18,
                             spaceBefore=11, spaceAfter=5, keepWithNext=True)
    caption = ParagraphStyle("Figure caption", parent=basic, fontSize=10, leading=12)
    center = ParagraphStyle("Center", parent=basic, alignment=TA_CENTER)
    cover = ParagraphStyle("Cover title", parent=center, fontName=bold_font, fontSize=22, leading=26)
    table_body = ParagraphStyle("Table body", parent=basic, fontSize=9.5, leading=11, spaceAfter=0)
    table_number = ParagraphStyle("Table number", parent=table_body, alignment=TA_RIGHT)
    story = [Paragraph("Alexandria National University", center), Spacer(1, 78), Paragraph(escape(TITLE), cover),
             Spacer(1, 25)]
    for line in ["Deep Learning Final Project", "Due 19 December 2026", "Team members and student IDs (administrative fields)",
                 "Teaching assistant and department (administrative fields)", "Experimental report" if complete else "Progress report"]:
        story.append(Paragraph(escape(line), center))
    story.append(PageBreak())
    for exhibit in elements:
        if exhibit.kind in ("heading", "paragraph"):
            if complete and exhibit.kind == "heading" and exhibit.value == "References":
                story.append(PageBreak())
            story.append(Paragraph(escape(exhibit.value), heading if exhibit.kind == "heading" else basic))
        elif exhibit.kind == "reference":
            label, url = exhibit.value
            story.append(Paragraph(f'{escape(label)} <link href="{escape(url)}" color="#196c57">Source</link>', basic))
        elif exhibit.kind == "table":
            columns = len(exhibit.value[0])
            widths = {3: [130, 90, 236], 5: [135, 60, 83, 83, 95], 6: [115, 63, 63, 63, 82, 70]}[columns]
            numeric = {1} if columns == 3 else set(range(1, columns))
            content = [[Paragraph(escape(str(value)), table_number if index in numeric else table_body)
                        for index, value in enumerate(row)] for row in exhibit.value]
            table = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8e1")),
                                      ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f4")]),
                                      ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.grey),
                                      ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
            if len(exhibit.value) <= 7:
                story.append(KeepTogether([table, Spacer(1, 7)]))
            else:
                story.extend([table, Spacer(1, 7)])
        elif exhibit.kind == "figure":
            width, height = ImageReader(str(exhibit.value)).getSize()
            scale = min(460 / width, 295 / height)
            pic = Image(str(exhibit.value), width=width * scale, height=height * scale)
            story.append(KeepTogether([pic, Spacer(1, 3), Paragraph(escape(exhibit.caption), caption)]))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 9)
        canvas.setFillColor(colors.HexColor("#425450"))
        canvas.drawCentredString(letter[0] / 2, 37, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(file), pagesize=letter, rightMargin=72, leftMargin=72, topMargin=62,
                            bottomMargin=57, title=TITLE, author="Alexandria National University project team")
    doc.build(story, onFirstPage=page, onLaterPages=page)
