import base64
import hashlib
import json
import os
import shutil
import socket
import subprocess
from io import BytesIO
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.utils.io import ROOT

MODEL_NAME = "qwen2.5vl:3b"
MODEL_BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
IMAGE_MIN_TOKENS = 196
IMAGE_MAX_TOKENS = 256
CONTEXT = 2048


def model_files():
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))
    location = root / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5vl" / "3b"
    manifest_bytes = location.read_bytes()
    manifest = json.loads(manifest_bytes)
    layer = next(item for item in manifest["layers"] if item["mediaType"] == "application/vnd.ollama.image.model")
    model = root / "blobs" / layer["digest"].replace(":", "-")
    if model.stat().st_size != layer["size"]:
        raise ValueError("Local Ollama model blob has a different size from its manifest")
    return model, layer["digest"], hashlib.sha256(manifest_bytes).hexdigest()


def server_executable():
    configured = os.environ.get("FLOWER_LLAMA_SERVER")
    if configured:
        return Path(configured)
    ollama = shutil.which("ollama")
    if ollama:
        installed = Path(ollama).parent / "lib" / "ollama" / "llama-server.exe"
        if installed.is_file():
            return installed
    appdata = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    for directory in (appdata, Path.home() / "AppData" / "Local"):
        installed = directory / "Programs" / "Ollama" / "lib" / "ollama" / "llama-server.exe"
        if installed.is_file():
            return installed
    executable = shutil.which("llama-server")
    if executable:
        return Path(executable)
    raise FileNotFoundError("Set FLOWER_LLAMA_SERVER to the Ollama-bundled llama-server executable")


def gpu_memory():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=8,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(result.stdout.splitlines()[0].strip()) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return 0


class LlamaVisionQwen:
    max_batch = 1
    options = {"temperature": 0, "seed": 104, "max_tokens": 16, "cache_prompt": True}

    def __init__(self, names):
        self.names = names
        self.client = build_opener(ProxyHandler({}))
        model, weights_digest, self.revision = model_files()
        requested = os.environ.get("FLOWER_QWEN_REVISION")
        if requested and requested.removeprefix("sha256:") != self.revision:
            raise ValueError("The Ollama manifest digest differs from the requested revision")
        exe = server_executable().resolve()
        with socket.socket() as address:
            address.bind(("127.0.0.1", 0))
            self.port = address.getsockname()[1]
        runtime = ROOT / ".cache" / "llama-vision"
        runtime.mkdir(parents=True, exist_ok=True)
        self.log = runtime / f"runner-{self.port}.log"
        flags = [
            "--model", str(model), "--mmproj", str(model), "--port", str(self.port), "--host", "127.0.0.1",
            "--offline", "--no-webui", "-c", str(CONTEXT), "-np", "1", "--no-jinja", "--chat-template", "chatml",
            "--image-min-tokens", str(IMAGE_MIN_TOKENS), "--image-max-tokens", str(IMAGE_MAX_TOKENS),
            "--flash-attn", "auto", "-b", "512", "-ub", "512", "-ngl", "99", "--device", "CUDA0", "--log-verbosity", "3",
        ]
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(exe.parent), str(exe.parent / "cuda_v12"), env.get("PATH", "")])
        cuda_dll = exe.parent / "cuda_v12" / "ggml-cuda.dll"
        if cuda_dll.is_file():
            env["GGML_BACKEND_PATH"] = str(cuda_dll)
        self.baseline_memory = gpu_memory()
        self.memory_bytes = 0
        with self.log.open("wb") as handle:
            self.process = subprocess.Popen([str(exe), *flags], stdout=handle, stderr=subprocess.STDOUT, env=env,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = perf_counter() + 200
            while perf_counter() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Native Qwen runtime failed. See {self.log}")
                try:
                    if self.request("/health", timeout=3).get("status") == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                sleep(1)
            else:
                raise RuntimeError(f"Native Qwen runtime did not become ready. See {self.log}")
        except BaseException:
            self.close()
            raise
        self.metadata = {
            "backend": "llama_cpp", "model_id": MODEL_NAME, "base_model_id": MODEL_BASE, "revision": self.revision,
            "model_blob_digest": weights_digest, "runtime_executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
            "weight_quantization": "Q4_K_M GGUF", "processor_id": "Ollama bundled llama.cpp mtmd Qwen2.5-VL processor",
            "processor": "Original RGB, lossless PNG, dynamic mtmd token budget", "image_min_tokens": IMAGE_MIN_TOKENS,
            "image_max_tokens": IMAGE_MAX_TOKENS, "attention": "flash attention auto", "context": CONTEXT,
            "device": "CUDA0",
            "chat_template": "chatml", "prompt_role": "system", "generation": self.options,
            "model_bytes": model.stat().st_size, "parameters": None,
            "gpu_memory_measurement": "NVIDIA device VRAM difference before loading and after warm-up",
        }

    def request(self, route, payload=None, timeout=180):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(f"http://127.0.0.1:{self.port}{route}", data=data, headers={"Content-Type": "application/json"})
        with self.client.open(request, timeout=timeout) as response:
            return json.load(response)

    def infer(self, images, prompt):
        from src.inference.qwen import prompt_text

        if len(images) != 1:
            raise ValueError("Native Qwen uses one image per request")
        start = perf_counter()
        buffer = BytesIO()
        images[0].save(buffer, format="PNG", compress_level=1)
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        result = self.request("/v1/chat/completions", {
            "model": MODEL_NAME, "stream": False, **self.options,
            "messages": [{"role": "system", "content": prompt_text(prompt, self.names)},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                      {"type": "text", "text": "Classify this image."}]}],
        })
        self.last_usage = result.get("usage", {})
        raw = result["choices"][0]["message"]["content"] or ""
        return [raw], (perf_counter() - start) * 1000

    def start_measurement(self):
        self.memory_bytes = max(0, gpu_memory() - self.baseline_memory)

    def memory(self):
        return self.memory_bytes

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=15)
