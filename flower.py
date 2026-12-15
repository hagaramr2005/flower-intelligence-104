import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Flower Intelligence 104 experiment and submission tools")
    parser.add_argument("command", choices=["prepare", "inspect", "train", "qwen", "ensemble", "lock", "evaluate",
                                            "figures", "report", "notebooks", "audit", "package", "demo", "run"])
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--data", type=Path, help="Instructor's extracted Data folder or its parent")
    parser.add_argument("--architectures", nargs="+", choices=["custom_cnn", "vgg", "resnet", "googlenet"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=["custom_cnn", "vgg", "resnet", "googlenet", "qwen", "ensemble"],
                        default="ensemble")
    parser.add_argument("--progress", action="store_true", help="Allow a progress ZIP when the final audit is incomplete")
    args = parser.parse_args()
    if args.data:
        os.environ["FLOWER_DATA"] = str(args.data.resolve())
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
    profile = args.profile
    command = args.command

    if command == "inspect":
        from src.training.engine import hardware, initialize_runtime
        print(hardware(initialize_runtime()))
    if command == "prepare" or (command == "run" and not (ROOT / "data/manifests/dataset_summary.json").exists()):
        from src.data.prepare import prepare
        prepare()
    if command in ["train", "run"]:
        from src.training.engine import train
        train(profile, args.architectures)
    if command in ["qwen", "run"]:
        from src.inference.qwen import validate_prompts
        validate_prompts(profile)
    if command in ["ensemble", "run"]:
        from src.evaluation.benchmark import validate_ensemble
        validate_ensemble(profile)
    if command in ["lock", "run"]:
        from src.evaluation.benchmark import freeze_selection
        freeze_selection(profile)
    if command in ["evaluate", "run"]:
        from src.evaluation.benchmark import benchmark_cnns, collect_test, verify_lock
        from src.experiments.registry import output_dir
        from src.inference.qwen import QwenClassifier, names_from_manifest, run_prompt
        lock = verify_lock(profile)
        if not (output_dir(profile) / "predictions" / "ensemble_test.csv").is_file():
            benchmark_cnns(profile)
        collect_test(profile)
        prompt = lock["qwen"]["prompt"]
        if not (output_dir(profile) / "predictions" / f"qwen_test_{prompt}.csv").is_file():
            os.environ["FLOWER_QWEN_REVISION"] = lock["qwen"]["revision"]
            os.environ["FLOWER_QWEN_BACKEND"] = lock["qwen"]["backend"]
            classifier = QwenClassifier(names_from_manifest())
            try:
                run_prompt(profile, "test", prompt, classifier)
            finally:
                classifier.close()
        collect_test(profile)
    if command in ["figures", "run"]:
        from src.visualization.figures import generate
        generate(profile)
    if command == "report":
        from src.experiments.report import build_report
        build_report(profile)
    if command == "notebooks":
        from src.experiments.notebooks import build
        build(profile)
    if command == "package":
        from src.experiments.package import package
        print(package(profile, progress=args.progress))
    if command == "audit":
        from src.experiments.package import audit
        print("Technical completion verified" if audit(profile) else "Completion status updated")
    if command == "demo":
        if args.image is None:
            parser.error("demo requires --image")
        from src.inference.demo import predict
        print(predict(args.image, profile, args.model))


if __name__ == "__main__":
    main()
