"""How a simulation signals that a design falls short.

Start with ``MLSysError`` to catch both failures below. A workload can run
out of memory, or it can fit and still miss a service target. Python handles
``ThermalThrottleWarning`` separately through its warning system.
"""

class MLSysError(Exception):
    """Common base for memory and service failures."""
    pass

class OOMError(MLSysError):
    """A workload needs more memory than the device has available.

    Subtract ``available_bytes`` from ``required_bytes`` to find the
    shortfall when the caller supplies both counts. Either can be ``None``.
    """
    def __init__(self, message, required_bytes=None, available_bytes=None):
        super().__init__(message)
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes

class ThermalThrottleWarning(UserWarning):
    """Sustained load may heat the chip enough to slow its clock."""
    pass

class SLAViolation(MLSysError):
    """The system misses a latency or throughput target in its service agreement."""
    pass
