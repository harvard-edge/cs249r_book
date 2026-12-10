"""
Example 05: Hugging Face Integration
------------------------------------
This script demonstrates how to dynamically import a model architecture
directly from the Hugging Face Hub, without needing to download the weights
or install heavy dependencies like `transformers` or `torch`.
"""
import mlsysim
from mlsysim.models.importer import import_hf_model

def main():
    print("Importing Mistral-7B directly from Hugging Face Hub...\n")

    # The importer estimates parameters from the public architecture configuration.
    mistral = import_hf_model("mistralai/Mistral-7B-v0.1")

    print(f"Model Name: {mistral.name}")
    print(f"Architecture: {mistral.architecture}")
    print(f"Parameters: {mistral.parameters:~P}")
    print(f"Layers: {mistral.layers}")
    print(f"Hidden Dim: {mistral.hidden_dim}")
    print(f"Attention Heads: {mistral.heads}")
    print(f"KV Heads: {mistral.kv_heads} (Grouped Query Attention)")

    print("\n--- Evaluating Mistral-7B on a single H100 ---")

    # 2. Evaluate the imported model just like a built-in model
    # (See Vol 1, Benchmarking)
    from mlsysim.solvers import SingleNodeModel
    prof = SingleNodeModel().solve(
        model=mistral,
        hardware=mlsysim.Hardware.Cloud.H100,
        batch_size=1,
        precision="fp16"
    )

    print(f"Latency (Batch 1): {prof.latency:.2f~P}")
    print(f"Memory Footprint: {prof.memory_footprint.to('GB'):.2f~P}")
    print(f"Bottleneck: {prof.bottleneck}")


if __name__ == "__main__":
    main()
