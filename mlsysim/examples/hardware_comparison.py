"""
Tutorial: Comparing Concrete Hardware
====================================
Models the Smart Doorbell across different real-world microcontrollers.
"""

import mlsysim

def main():
    scenario = mlsysim.Scenarios.SmartDoorbell
    
    devices = [
        mlsysim.Hardware.Tiny.nRF52840,
        mlsysim.Hardware.Tiny.ESP32_S3,
        mlsysim.Hardware.Tiny.HimaxWE1,
    ]
    
    for hw in devices:
        print("\n--- Evaluating " + hw.name + " ---")
        test_scenario = scenario.model_copy(update={"system": hw})
        
        result = test_scenario.evaluate()
        print(result.scorecard())

if __name__ == "__main__":
    main()
