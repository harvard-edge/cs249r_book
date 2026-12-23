"""
Example 04: The Data Wall
-------------------------
This script demonstrates the "Data Wall" concept from Volume 2, Lab 4.
It shows how faster GPUs can actually result in lower utilization if the 
storage bandwidth cannot keep up with the compute demand.
"""
import mlsysim
from mlsysim.core.units import Q_

def main():
    print("Evaluating ResNet-50 Training Data Pipeline...\n")

    # 1. Define the Workload
    model = mlsysim.Models.Vision.ResNet50
    batch_size = 256
    
    # Calculate data demand per step
    # ResNet50 input: 224x224x3 FP16 (2 bytes)
    bytes_per_sample = 224 * 224 * 3 * 2
    batch_bytes = bytes_per_sample * batch_size * Q_("1 byte")
    
    # 2. Define the Hardware Targets
    v100 = mlsysim.Hardware.Cloud.V100
    a100 = mlsysim.Hardware.Cloud.A100
    h100 = mlsysim.Hardware.Cloud.H100
    
    # 3. Define the Storage (A standard NVMe SSD)
    storage_bw = Q_("3.0 GB/s")
    
    print(f"Storage Bandwidth: {storage_bw}")
    print(f"Batch Data Size: {batch_bytes.to('MB'):.2f~P}\n")
    
    print(f"{'GPU':<10} | {'Device Step':<15} | {'I/O Time':<15} | {'Busy Fraction':<15}")
    print("-" * 65)
    
    for hw in [v100, a100, h100]:
        # Calculate Compute Time (See Vol 1, Data Engineering)
        from mlsysim.solvers import SingleNodeModel
        prof = SingleNodeModel().solve(
            model=model,
            hardware=hw,
            batch_size=batch_size,
            precision="fp16",
            is_training=True
        )
        t_device = prof.latency
        
        # Calculate I/O Time
        t_io = (batch_bytes / storage_bw).to("ms")
        
        # Loading the next batch overlaps the current device step. In steady
        # state, the slower stage sets the interval between completed batches.
        utilization = t_device / max(t_device, t_io)
        
        print(f"{hw.name:<10} | {t_device.m_as('ms'):.1f} ms        | {t_io.m_as('ms'):.1f} ms        | {utilization.m_as('dimensionless') * 100:.1f}%")

    print("\nWhen the device step is shorter than the input time, the GPU waits for the next batch.")

if __name__ == "__main__":
    main()
