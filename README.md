# Flower Intelligence 104

## Download the complete submission

The [v1.0.0 release](https://github.com/hagaramr2005/flower-intelligence-104/releases/tag/v1.0.0) contains the verified submission ZIP, including all 52 epoch checkpoints, the 12 executed notebooks, evaluated predictions, figures, and the PDF and DOCX reports. Use the extracted release bundle to restore CNN checkpoints for inference.

Alexandria National University Deep Learning Final Project. This repository reproduces comparisons among a custom CNN, VGG16, ResNet50, GoogLeNet, a zero-shot Qwen2.5-VL checkpoint and a four-CNN ensemble.

[Completion status](COMPLETION_STATUS.md) describes measured evidence and pending stages. [Requirements traceability](REQUIREMENTS_TRACEABILITY.md) maps that evidence to the assignment. The report cover contains fields for the team of five to seven students, IDs, TA and IS or DS department. Confirm these fields with the team before submission.

## Data

Download and extract the instructor’s `DL_Final_Project.zip` from the linked Drive folder. Set `FLOWER_DATA` to the extracted directory that contains `train` and `test`, or pass it with `--data`. The supplied distribution includes numeric class folders, `Classes.txt` and labels for the held-out test. The data acquisition record documents the local archive and the CRC checks against extracted images. [Instructor dataset folder](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing)

The preparation script reads the supplied folder format and can extract a single-resolution TFRecord distribution when TensorFlow and the official class names are available. With the verified folder manifests in place, training, evaluation, and figure generation can also read the instructor ZIP directly. The upstream Kaggle competition data has a different test-label arrangement. Use the instructor archive for the assignment’s held-out benchmark.

## Windows and NVIDIA GPU

Use Python 3.11. Run `./SETUP_PROJECT.ps1` from PowerShell to install the CUDA 12.8 PyTorch pair in a local virtual environment and print the detected hardware. Activate that environment for direct Python commands. Install Ollama and pull `qwen2.5vl:3b`. The measured full study uses the Ollama-bundled `llama-server` executable directly on CUDA, with the original quantized Ollama model blob and a fixed 196–256 image-token budget. Set `FLOWER_LLAMA_SERVER` if automatic detection cannot find the executable. The study records the upstream 3B model identifier, Ollama model ID, manifest and weight digests, executable checksum and processor settings. No adapter is trained.

```powershell
$env:FLOWER_DATA = 'C:/path/to/DL_Final_Project/Data'
./SETUP_PROJECT.ps1
./.venv/Scripts/Activate.ps1
ollama pull qwen2.5vl:3b
$env:FLOWER_QWEN_BACKEND = 'llama_cpp'
python flower.py prepare
python flower.py run --profile smoke
python flower.py run --profile full
python -m pytest -q tests --junitxml=experiments/logs/tests.xml
python flower.py notebooks --profile full
python flower.py report --profile full
python flower.py package --profile full
```

Independent stages are available through `train`, `qwen`, `ensemble`, `lock`, `evaluate`, `figures` and `demo`. Rerun a stage to resume. CNN training resumes from the latest complete epoch. Qwen resumes from line-delimited prediction journals and verifies image ordering, model revision, prompts and manifest hashes. The full-profile test runner requires a prior selection lock.

```powershell
python flower.py demo --image 'C:/path/to/image.png' --model ensemble
python flower.py train --profile full --architectures resnet
python flower.py audit
```

## Google Colab GPU alternative

Select a GPU runtime, supply the extracted instructor data and use the same project directory and split seed. Keep checkpoints and results on a persistent mounted drive, or copy them there before a runtime ends. Use separate result directories for measurements on different hardware.

```python
from pathlib import Path
import os
from google.colab import drive

drive.mount("/content/drive")
os.chdir("/content/drive/MyDrive/FLOWER_INTELLIGENCE_104")
os.environ["FLOWER_DATA"] = "/content/drive/MyDrive/DL_Final_Project/Data"
os.environ["FLOWER_QWEN_BACKEND"] = "transformers"
os.environ["FLOWER_QWEN_REVISION"] = "f9adca15cefb612e7f03a1c8a5fddb920b1786f3"
```

```bash
!python -m pip install -r requirements.txt bitsandbytes
!python flower.py inspect
!python flower.py prepare
!python flower.py run --profile full
```

The Colab configuration uses the named 4-bit Hugging Face conversion. Keep its measurements tied to the revision and runtime recorded in that run. Use the same backend when resuming a Qwen comparison. For exact Qwen benchmark reproduction, supply the locked Ollama model blob and bundled CUDA llama-server binary and set `FLOWER_QWEN_BACKEND=llama_cpp`. The API-based `ollama` backend is also available as a separate experiment.

## Protocol and evidence

- The smoke profile uses small subsets of the development pool for pipeline verification. Its diagnostic holdout excludes the official test images. Full-profile CNN configurations appear in `experiments/configs/full/registry.json`, with augmentation, learning-rate and weight-decay comparisons. Full CNN runs use the same stratified split.
- Transfer checkpoints store an immutable `imagenet_base.pt` plus each epoch’s changed tensors, training state and configuration. Both pieces reconstruct the complete model. The custom CNN snapshots store the full state directly. `latest.json` and `best.json` identify the epoch files.
- The pretrained backbones are VGG16 ImageNet-1K V1, ResNet50 ImageNet-1K V2, and GoogLeNet ImageNet-1K V1 from torchvision. The VGG model uses its pretrained convolutional stack with global pooling. The last VGG convolution, final ResNet bottleneck and last GoogLeNet Inception module are the backbones’ fine-tuned layers.
- Model and epoch selection maximize validation macro F1, with validation accuracy as a tie-breaker. Each fine-tuning ablation starts at the same selected frozen checkpoint for that architecture. Ensemble weights normalize the selected CNNs’ validation macro F1.
- Final timing starts after loading and decoding the source image. It includes model preprocessing, inference and prediction decoding, excludes warm-up, and uses batch size one. The Qwen latency includes loopback transport. The serial ensemble estimate sums the four measured CNN calls and measured vote computation.
- Final outputs appear in `results/full`. Prediction rows retain source IDs and labels, and Qwen files retain complete generated responses and invalid flags. The final archive includes the models, metadata and evidence needed to rerun or audit the benchmark.

Notebook cells display available artifacts when executed. To rerun the associated computation, set `FLOWER_RERUN=1` and configure `FLOWER_DATA` before launching the kernel. Use `FLOWER_DEMO_IMAGE` and `FLOWER_DEMO_MODEL` in the inference notebook for a different example.
