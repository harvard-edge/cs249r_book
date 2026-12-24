#!/usr/bin/env python3
"""Original PythonTaxTimeline scenario constants. PYTHONPATH=mlsysim /tmp/venv/bin/python this.py"""
import json
from mlsysim import Scenarios,microsecond
chain=Scenarios.ElementwiseFiveOpFusion
us=lambda q:q.to(microsecond).magnitude
kernel_time=1 # chapter-declared illustrative small-kernel microseconds
fused_efficiency=.8 # original PythonTaxTimeline scenario, not a general fusion law
fused_compute=chain.chain_length*kernel_time*fused_efficiency
print(json.dumps(dict(n_ops=chain.chain_length,dispatch_us=us(chain.dispatch),kernel_us=kernel_time,launch_us=us(chain.launch),fused_compute_us=fused_compute,eager_us=us(chain.unfused_overhead)+chain.chain_length*kernel_time,compiled_us=us(chain.fused_overhead)+fused_compute)))
