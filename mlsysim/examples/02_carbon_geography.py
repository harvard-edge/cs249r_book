#!/usr/bin/env python3
"""
Example 2: The Carbon Impact of Geography
-----------------------------------------
This script demonstrates the "Macro" capabilities of the framework,
showing how the physical location of a datacenter radically alters 
the environmental impact of training a model.
"""
import mlsysim
from mlsysim.solvers import SustainabilityModel

def main():
    print("Evaluating a 30-day training run on 256x H100 GPUs...\n")

    # 1. Define the Cluster
    fleet = mlsysim.Systems.Clusters.Research_256

    # 2. Define the Solver
    solver = SustainabilityModel()

    # 3. Evaluate in Poland (Coal heavy grid)
    res_poland = solver.solve(
        fleet=fleet, 
        duration_days=30, 
        datacenter=mlsysim.Infrastructure.Grids.Poland,
        mfu=0.45
    )
    
    # 4. Evaluate in Quebec (Hydroelectric heavy grid)
    res_quebec = solver.solve(
        fleet=fleet, 
        duration_days=30, 
        datacenter=mlsysim.Infrastructure.Grids.Quebec,
        mfu=0.45
    )

    print(f"Facility energy (Poland): {res_poland.total_energy_kwh.to('MWh'):.1f~P}")
    print(f"Facility energy (Quebec): {res_quebec.total_energy_kwh.to('MWh'):.1f~P}")
    print("-" * 40)
    print(f"Carbon Footprint (Poland): {res_poland.carbon_footprint_kg / 1000:,.1f} Tonnes")
    print(f"Carbon Footprint (Quebec): {res_quebec.carbon_footprint_kg / 1000:,.1f} Tonnes")
    print("-" * 40)
    
    ratio = res_poland.carbon_footprint_kg / res_quebec.carbon_footprint_kg
    print(f"Modeled operational emissions ratio (Poland / Quebec): {ratio:.1f}")

if __name__ == "__main__":
    main()
