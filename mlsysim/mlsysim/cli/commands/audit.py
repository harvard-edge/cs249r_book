import typer
import platform
import subprocess
import shutil
from typing import Optional
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, resolve_output_format
from mlsysim.cli.exceptions import error_shield
from mlsysim.cli.schemas import _resolve_model
from mlsysim.cli.renderers import print_json
from mlsysim.show import info, banner
from mlsysim.hardware import Hardware
from mlsysim.engine.evaluation import SystemEvaluator

def _get_gpu_info():
    """Attempt to detect local GPU specifications."""
    gpu_name = "Generic Accelerator"
    if platform.system() == "Darwin":
        try:
            cpu_info = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
            if "Apple" in cpu_info:
                return f"Apple {cpu_info.split(' ')[1]} Series", "MacBook"
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            pass
    elif platform.system() == "Linux" or platform.system() == "Windows":
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).decode().strip()
                return out, "NVIDIA GPU"
            except (subprocess.CalledProcessError, FileNotFoundError, OSError):
                pass
    return gpu_name, "CPU/Generic"

def audit_main(
    ctx: typer.Context,
    workload: str = typer.Option("Llama3_8B", "--workload", "-w", help="Workload to audit against (e.g. Llama3_8B, ResNet50)"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """
    **Compare two registry-based performance estimates.**

    Detects the local accelerator family and selects a reference device. On an unrecognized host the reference is a Jetson Orin NX.
    """
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown"})

    with error_shield(output_format=output_format):
        # 1. Hardware Detection
        gpu_name, gpu_type = _get_gpu_info()
        os_info = f"{platform.system()} {platform.release()}"

        # 2. Mapping to Registry
        # For the audit, we'll pick a "reference" if we can't find the exact match
        reference_selection = "device family"
        if "H100" in gpu_name:
            ref_hardware = Hardware.Cloud.H100
        elif "A100" in gpu_name:
            ref_hardware = Hardware.Cloud.A100
        elif "Apple" in gpu_name:
            ref_hardware = Hardware.Workstation.MacBookM3Max
        else:
            ref_hardware = Hardware.Edge.JetsonOrinNX
            reference_selection = "fallback"

        # 3. Running Simulation
        model_obj = _resolve_model(workload)
        benchmark_precision = "fp16"

        eval_obj = SystemEvaluator.evaluate(
            scenario_name=f"Audit: {ref_hardware.name} running {workload}",
            model_obj=model_obj,
            hardware_obj=ref_hardware,
            batch_size=1,
            precision=benchmark_precision,
            efficiency=0.45
        )

        # 4. H100 comparison baseline
        h100_eval = SystemEvaluator.evaluate(
            scenario_name="H100 Baseline",
            model_obj=model_obj,
            hardware_obj=Hardware.Cloud.H100,
            batch_size=1,
            precision=benchmark_precision,
            efficiency=0.45
        )

        feasible = eval_obj.feasibility.status == "PASS"
        baseline_feasible = h100_eval.feasibility.status == "PASS"
        ratio = (h100_eval.performance.metrics["latency"] / eval_obj.performance.metrics["latency"]
                 if feasible and baseline_feasible else None)
        speed = f"{ratio:.2f}x" if ratio is not None else "unavailable (capacity exceeded)"
        comparison = f"{ref_hardware.name} and H100 estimates at {benchmark_precision}"

        if output_format == "json":
            payload = {
                "workload": workload,
                "environment": {
                    "os": os_info,
                    "processor": platform.processor(),
                    "accelerator": gpu_name,
                    "type": gpu_type,
                },
                "reference_hardware": ref_hardware.name,
                "reference_selection": reference_selection,
                "feasible": feasible,
                "baseline_feasible": baseline_feasible,
                "throughput_unit": "samples/s",
                "estimated_latency_ms": float(eval_obj.performance.metrics["latency"]),
                "estimated_throughput": float(eval_obj.performance.metrics["throughput"]),
                "bottleneck": eval_obj.performance.summary,
                "h100_relative_speed": ratio,
                "benchmark": comparison,
            }
            print_json(payload)
            return

        if output_format == "markdown":
            print(f"## MLSys·im Local Hardware Audit: {workload}")
            print("\n### Local Environment")
            print(f"- **OS**: {os_info}")
            print(f"- **Processor**: {platform.processor()}")
            print(f"- **Accelerator**: {gpu_name}")
            print(f"- **Type**: {gpu_type}")
            print("\n### Theoretical Results")
            print(f"- **Reference device**: {ref_hardware.name} ({reference_selection})")
            print(f"- **Estimated latency**: {eval_obj.performance.metrics['latency']:.2f} ms")
            print(f"- **Estimated throughput**: {eval_obj.performance.metrics['throughput']:.2f} samples/s")
            print(f"- **Bottleneck**: {eval_obj.performance.summary}")
            print(f"- **H100-relative speed**: {speed}")
            return

        banner("MLSys·im LOCAL HARDWARE AUDIT")

        info("Local Environment",
             OS=os_info,
             Processor=platform.processor(),
             Accelerator=gpu_name,
             Type=gpu_type)

        info("Audit Results (Theoretical)",
             Workload=workload,
             Reference_Device=f"{ref_hardware.name} ({reference_selection})",
             Est_Latency=f"{eval_obj.performance.metrics['latency']:.2f} ms",
             Est_Throughput=f"{eval_obj.performance.metrics['throughput']:.2f} samples/s",
             Bottleneck=eval_obj.performance.summary)

        print("\n" + "-" * 44)
        print(f"H100-relative speed: {speed}")
        print(f"Comparison: {comparison}")
        print("-" * 44)
