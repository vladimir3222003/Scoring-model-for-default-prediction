import argparse
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import psutil
import torch

from pd_model.production import MODEL_DIR, PROJECT_ROOT, REPORTS_DIR, save_json
from pd_model.production.inference import (
    create_onnx_session,
    load_pytorch_model,
    load_test_arrays,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch и ONNX")
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128, 512]
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--load-concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--load-requests", type=int, default=64)
    parser.add_argument("--load-batch-size", type=int, default=32)
    parser.add_argument("--skip-load", action="store_true")
    return parser.parse_args()


def get_cpu_name():
    if platform.system() == "Windows":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor).Name",
        ]
        return subprocess.check_output(command, text=True).strip()
    return platform.processor()


def get_hardware_info():
    gpu_info = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "vram_bytes": int(properties.total_memory),
            "compute_capability": (
                ".".join(map(str, properties.major_minor))
                if hasattr(properties, "major_minor")
                else f"{properties.major}.{properties.minor}"
            ),
        }

    return {
        "cpu_model": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_bytes": int(psutil.virtual_memory().total),
        "gpu": gpu_info,
        "platform": platform.platform(),
    }


def synchronize_if_needed(use_cuda):
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_inference(runner, batch, warmup, repeats, use_cuda=False):
    for _ in range(warmup):
        runner(batch)
    synchronize_if_needed(use_cuda)

    durations = []
    for _ in range(repeats):
        synchronize_if_needed(use_cuda)
        started = time.perf_counter()
        runner(batch)
        synchronize_if_needed(use_cuda)
        durations.append(time.perf_counter() - started)

    durations = np.asarray(durations)
    mean_seconds = float(durations.mean())
    return {
        "mean_batch_ms": mean_seconds * 1000,
        "median_batch_ms": float(np.median(durations)) * 1000,
        "p95_batch_ms": float(np.percentile(durations, 95)) * 1000,
        "mean_sample_latency_ms": mean_seconds * 1000 / len(batch),
        "throughput_samples_per_sec": len(batch) / mean_seconds,
    }


def pytorch_runner(model, device):
    def run(batch):
        tensor = torch.from_numpy(batch).to(device)
        with torch.inference_mode():
            return model(tensor).cpu().numpy()

    return run


def onnx_runner(session):
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    def run(batch):
        return session.run([output_name], {input_name: batch})[0]

    return run


def run_latency_benchmarks(X_test, configurations, args, skipped):
    rows = []
    for configuration in configurations:
        for batch_size in args.batch_sizes:
            if batch_size > len(X_test):
                skipped.append(
                    {
                        "test": f"{configuration['name']} batch {batch_size}",
                        "reason": "Размер больше test-выборки",
                    }
                )
                continue

            batch = np.ascontiguousarray(X_test[:batch_size])
            print(f"{configuration['name']}, batch={batch_size}")
            measurements = measure_inference(
                configuration["runner"],
                batch,
                args.warmup,
                args.repeats,
                configuration["device"] == "cuda",
            )
            rows.append(
                {
                    "configuration": configuration["name"],
                    "framework": configuration["framework"],
                    "precision": (
                        "FP32" if "int8" not in configuration["name"] else "INT8"
                    ),
                    "device": configuration["device"],
                    "execution_provider": configuration["execution_provider"],
                    "batch_size": batch_size,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    **measurements,
                }
            )
    return rows


def run_load_tests(X_test, args):
    rows = []
    batch = np.ascontiguousarray(X_test[: args.load_batch_size])
    model_paths = {
        "onnx_fp32_cpu": MODEL_DIR / "mlp_fp32.onnx",
        "onnx_int8_cpu": MODEL_DIR / "mlp_int8.onnx",
    }

    for name, model_path in model_paths.items():
        session = create_onnx_session(
            model_path, providers=["CPUExecutionProvider"], num_threads=1
        )
        runner = onnx_runner(session)
        for _ in range(4):
            runner(batch)

        for concurrency in args.load_concurrency:

            def timed_request(_):
                started = time.perf_counter()
                runner(batch)
                return time.perf_counter() - started

            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                durations = list(executor.map(timed_request, range(args.load_requests)))
            wall_time = time.perf_counter() - started
            durations = np.asarray(durations)
            row = {
                "configuration": name,
                "execution_provider": "CPUExecutionProvider",
                "session_threads": 1,
                "batch_size": len(batch),
                "concurrency": concurrency,
                "requests": args.load_requests,
                "wall_time_sec": wall_time,
                "mean_request_ms": float(durations.mean()) * 1000,
                "median_request_ms": float(np.median(durations)) * 1000,
                "p95_request_ms": float(np.percentile(durations, 95)) * 1000,
                "throughput_samples_per_sec": (
                    len(batch) * args.load_requests / wall_time
                ),
            }
            rows.append(row)
            print(
                f"Load {name}, concurrency={concurrency}: "
                f"{row['throughput_samples_per_sec']:.1f} samples/sec"
            )
    return rows


def build_configurations(args, skipped):
    configurations = []
    cpu_model = load_pytorch_model(MODEL_DIR, device="cpu")
    configurations.append(
        {
            "name": "pytorch_fp32_cpu",
            "framework": "PyTorch",
            "device": "cpu",
            "execution_provider": "PyTorch CPU",
            "runner": pytorch_runner(cpu_model, "cpu"),
        }
    )

    for precision in ["fp32", "int8"]:
        session = create_onnx_session(
            MODEL_DIR / f"mlp_{precision}.onnx",
            providers=["CPUExecutionProvider"],
            num_threads=args.threads,
        )
        configurations.append(
            {
                "name": f"onnx_{precision}_cpu",
                "framework": "ONNX Runtime",
                "device": "cpu",
                "execution_provider": ", ".join(session.get_providers()),
                "runner": onnx_runner(session),
            }
        )

    if torch.cuda.is_available():
        cuda_model = load_pytorch_model(MODEL_DIR, device="cuda")
        configurations.append(
            {
                "name": "pytorch_fp32_cuda",
                "framework": "PyTorch",
                "device": "cuda",
                "execution_provider": "PyTorch CUDA",
                "runner": pytorch_runner(cuda_model, "cuda"),
            }
        )
    else:
        skipped.append(
            {
                "test": "pytorch_fp32_cuda",
                "reason": "torch.cuda.is_available() вернул False",
            }
        )

    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            cuda_session = create_onnx_session(
                MODEL_DIR / "mlp_fp32.onnx",
                providers=["CUDAExecutionProvider"],
                num_threads=args.threads,
            )
            if "CUDAExecutionProvider" not in cuda_session.get_providers():
                raise RuntimeError(
                    "ONNX Runtime создал сессию без CUDAExecutionProvider; "
                    "CPU fallback запрещён для GPU benchmark"
                )
            configurations.append(
                {
                    "name": "onnx_fp32_cuda",
                    "framework": "ONNX Runtime",
                    "device": "cuda",
                    "execution_provider": ", ".join(cuda_session.get_providers()),
                    "runner": onnx_runner(cuda_session),
                }
            )
        except Exception as error:
            skipped.append(
                {
                    "test": "onnx_fp32_cuda",
                    "reason": f"Не удалось создать CUDA-сессию: {error}",
                }
            )
    else:
        skipped.append(
            {
                "test": "onnx_fp32_cuda",
                "reason": "CUDAExecutionProvider отсутствует в ONNX Runtime",
            }
        )

    return configurations


def main():
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    X_test, _ = load_test_arrays(MODEL_DIR, test_path)
    skipped = []
    configurations = build_configurations(args, skipped)
    benchmark_rows = run_latency_benchmarks(X_test, configurations, args, skipped)
    pd.DataFrame(benchmark_rows).to_csv(
        REPORTS_DIR / "benchmark_results.csv", index=False
    )

    load_rows = []
    if not args.skip_load:
        load_rows = run_load_tests(X_test, args)
        pd.DataFrame(load_rows).to_csv(
            REPORTS_DIR / "load_test_results.csv", index=False
        )

    summary = {
        "hardware": get_hardware_info(),
        "versions": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "pytorch_cuda": torch.version.cuda,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "available_onnxruntime_providers": ort.get_available_providers(),
        "settings": {
            "batch_sizes": args.batch_sizes,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "torch_threads": args.threads,
            "onnx_session_threads": args.threads,
            "load_concurrency": args.load_concurrency,
            "load_requests_per_level": args.load_requests,
            "load_batch_size": args.load_batch_size,
            "load_test_executed": not args.skip_load,
        },
        "measurement_scope": (
            "Model loading is excluded. GPU latency includes CPU-to-GPU input "
            "transfer and returning output to CPU."
        ),
        "completed_configurations": [item["name"] for item in configurations],
        "skipped_tests": skipped,
    }
    save_json(summary, REPORTS_DIR / "benchmark_summary.json")
    print(pd.DataFrame(benchmark_rows).to_string(index=False))
    print(f"Результаты сохранены в {REPORTS_DIR}")


if __name__ == "__main__":
    main()
