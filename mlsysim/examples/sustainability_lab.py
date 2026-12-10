"""
Sustainability Lab: Carbon-Aware Fleet Design
=============================================
This lab teaches students how to model the 'Hierarchy of Environment'
by comparing the same GPU fleet across different regional grids.
"""

import mlsysim
from mlsysim.infrastructure.types import Datacenter
from mlsysim.solvers import SustainabilityModel
from mlsysim.systems.types import Fleet

def main():
    print("Scenario: Training Llama-3-70B on 512 H100 GPUs for 30 days\n")
    
    # 1. Setup the Fleet
    node = mlsysim.Systems.Nodes.DGX_H100
    fleet = Fleet(
        name="Frontier Training Cluster",
        node=node,
        count=64, # 64 nodes * 8 GPUs = 512 GPUs
        fabric=mlsysim.Systems.Fabrics.InfiniBand_NDR
    )
    
    # 2. Define our Experimental Regions
    experiments = [
        {"name": "Poland", "grid": mlsysim.Infrastructure.Grids.Poland},
        {"name": "Quebec", "grid": mlsysim.Infrastructure.Grids.Quebec}
    ]
    
    print(f"{'Region':<25} | {'PUE':<6} | {'Energy (MWh)':<12} | {'Carbon (Tonnes)':<12}")
    print("-" * 65)
    
    solver = SustainabilityModel()
    
    emissions = {}
    for exp in experiments:
        # We'll assume a liquid-cooled profile override
        dc = Datacenter(name="Custom DC", grid=exp['grid'], pue_override=1.06)
        
        impact = solver.solve(fleet, duration_days=30, datacenter=dc)
        
        energy_mwh = impact.total_energy_kwh.m_as('megawatt_hour')
        carbon_tonnes = impact.carbon_footprint_kg / 1000.0
        emissions[exp['name']] = carbon_tonnes
        
        print(f"{exp['name']:<25} | {dc.pue:<6.2f} | {energy_mwh:<12.1f} | {carbon_tonnes:<12.1f}")

    reduction = 1 - emissions["Quebec"] / emissions["Poland"]
    print(f"\nModeled reduction in operational emissions in Quebec: {reduction:.1%}")

if __name__ == "__main__":
    main()
