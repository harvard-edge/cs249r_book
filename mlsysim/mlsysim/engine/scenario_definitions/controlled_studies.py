"""How a change in work affects runtime and how a change in placement affects feasibility.

Start with ``TaskFactorCard`` to trace the units from samples to seconds. Compare cards in
``TaskFactorStudyScenario`` to see which changes also meet a quality requirement. For a choice
between local and remote execution, ``PlacementStudyScenario`` supplies the device limits,
network conditions and workload for each setting. These records hold inputs for comparison.
They do not time a device or choose a deployment.
"""

from typing import Dict, Optional
from pydantic import BaseModel, ConfigDict
from ...core.types import Quantity
from ...core.provenance import Provenance
from .base import BaseScenario


class TaskFactorCard(BaseModel):
    """A host processes a batch of samples at a known rate.

    Each sample requires some number of operations. Multiply the total work by the time per
    operation to recover the duration, 20 seconds for the baseline card in the example study.
    A shorter run tells you nothing about the quality unless the card also supplies
    ``quality_pct``.

    Notes
    -----
    Equation: duration = ``samples * ops_per_sample * seconds_per_op``.
    Assumptions: All samples share the supplied work and realized execution rate.
    Excludes: Training dynamics and a predicted quality response.

    References
    ----------
    Derivation: Multiplying sample count, work per sample, and seconds per operation
    gives the declared host duration; quality is supplied independently.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> Scenarios.ControlledTaskFactors.cards["unverified"].quality_pct is None
    True
    """
    __module__ = "mlsysim.engine.scenario_types"
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)
    label: str
    samples: int
    ops_per_sample: Quantity  # operations per sample
    seconds_per_op: Quantity  # elapsed seconds per operation
    quality_pct: Optional[float]  # supplied percent, or None if unknown
    factor: str  # which term changes relative to the baseline


class TaskFactorStudyScenario(BaseScenario):
    """Several versions of a task run on the same host.

    Compare each entry in ``cards`` with the baseline to see which factor changes the runtime.
    The example supplies illustrative quality percentages independently of runtime. Compare
    each with ``quality_floor_pct``. A faster version with missing
    quality still has a calculable duration, but there is no evidence that it passes.

    Notes
    -----
    Equation: the quality test requires a supplied percentage at or above the floor.
    Assumptions: Cards describe one fixed host and carry independent quality inputs.
    Excludes: Learned quality prediction, selection overhead, and device calibration.

    References
    ----------
    Derivation: Compare a separately supplied quality percentage with the fixed
    acceptance floor; missing values cannot establish acceptance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> Scenarios.ControlledTaskFactors.cards["baseline"].samples > 0
    True
    """
    __module__ = "mlsysim.engine.scenario_types"
    version: str
    quality_floor_pct: float
    shift_options: tuple[int, ...]  # population shifts in percentage points
    capability_options: tuple[float, ...]  # host capability multipliers
    cards: Dict[str, TaskFactorCard]  # task variants indexed by name
    provenance: Provenance


class PlacementStudyScenario(BaseScenario):
    """A device can process its input locally or send it to a remote service.

    Local execution needs enough memory on the device. Remote execution adds time to send the
    input and bring the answer back. Read the selected track in ``fixtures`` to compare both
    paths against the same deadline. A faster remote processor can still finish later.

    Notes
    -----
    Equation: local memory headroom = memory capacity minus workload memory in the selected track.
    Remote time adds local preprocessing, upload, round-trip propagation, remote execution
    and response download. Divide each transfer size in bits by the link rate in bits per
    second. Compare the sum with local execution time.
    Assumptions: Both directions use the same rate. The tracks supply illustrative inputs.
    Excludes: Measured deployment performance and certification of a target device.

    References
    ----------
    Use ``placement_accounting("tinyml")`` in
    the lab module ``v1_02_experiments`` with inputs from ``placement_study.json``.
    The catalog checks track identities against the journeys from the following loader.
    Implementation reference: ``mlsysim.engine.deployment_journeys.load_deployment_journeys``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> "tinyml" in Scenarios.PlacementStudy.fixtures["tracks"]
    True
    """
    __module__ = "mlsysim.engine.scenario_types"
    version: str
    fixtures: dict  # tracks and shared settings for the placement comparisons
    provenance: Provenance
