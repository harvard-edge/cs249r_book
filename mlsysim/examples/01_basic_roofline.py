#!/usr/bin/env python3
"""
Example 1: The Roofline Model
-----------------------------
This script demonstrates the absolute core of the MLSys·im framework:
evaluating a workload against a specific piece of hardware to find the bottleneck.
"""
import mlsysim

def main():
    print("Evaluating Llama-3 8B on an NVIDIA A100 vs H100...\n")

    # 1. Define the Workload
    model = mlsysim.Models.Language.Llama3_8B

    # 2. Define the Hardware targets
    a100 = mlsysim.Hardware.Cloud.A100
    h100 = mlsysim.Hardware.Cloud.H100

    # 3. Evaluate the A100 (See Vol 1, Benchmarking)
    from mlsysim.solvers import SingleNodeModel
    print("--- A100 Performance ---")
    prof_a100 = SingleNodeModel().solve(
        model=model,
        hardware=a100,
        batch_size=1,
        precision="fp16"
    )
    print(prof_a100.summary())

    print("\n--- H100 Performance ---")
    # 4. Evaluate the H100
    prof_h100 = SingleNodeModel().solve(
        model=model,
        hardware=h100,
        batch_size=1,
        precision="fp16"
    )
    print(prof_h100.summary())
    
    speedup = (prof_a100.latency / prof_h100.latency).m_as("")
    print(f"\nModeled H100 speedup at batch size one: {speedup:.2f}x")
    print("Compare the memory-transfer and compute times on each device.")

if __name__ == "__main__":
    main()
