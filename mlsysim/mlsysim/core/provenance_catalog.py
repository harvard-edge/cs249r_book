"""Shared provenance records (stable ids, single definition)."""

from __future__ import annotations

from .provenance import Provenance, ProvenanceKind


def _ds(
    id: str,
    ref: str,
    url: str,
    *,
    verified: str = "2026-03-06",
    notes: str | None = None,
) -> Provenance:
    """Creates a Provenance object for a hardware datasheet or technical specification."""
    return Provenance(
        id=id,
        kind=ProvenanceKind.DATASHEET,
        ref=ref,
        url=url,
        verified=verified,
        notes=notes,
    )


def _lit(
    id: str,
    ref: str,
    *,
    url: str | None = None,
    verified: str = "2026-03-06",
    notes: str | None = None,
) -> Provenance:
    """Creates a Provenance object for peer-reviewed literature or academic whitepapers."""
    return Provenance(
        id=id,
        kind=ProvenanceKind.LITERATURE,
        ref=ref,
        url=url,
        verified=verified,
        notes=notes,
    )


def _est(
    id: str,
    ref: str,
    notes: str,
    *,
    url: str | None = None,
    verified: str = "2026-03-06",
) -> Provenance:
    """Creates a Provenance object for expert estimates or rules of thumb."""
    return Provenance(
        id=id,
        kind=ProvenanceKind.ESTIMATE,
        ref=ref,
        url=url,
        verified=verified,
        notes=notes,
    )


def _conv(id: str, ref: str, *, notes: str | None = None) -> Provenance:
    """Creates a Provenance object for widely accepted industry conventions."""
    return Provenance(
        id=id,
        kind=ProvenanceKind.CONVENTION,
        ref=ref,
        verified="2026-03-06",
        notes=notes,
    )


# --- Grid and reference anchors ---
IEA_WEO_2023 = Provenance(
    id="prov:iea-weo-2023-carbon",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="IEA World Energy Outlook 2023 (macro-regional electricity statistics)",
    url="https://www.iea.org/reports/world-energy-outlook-2023",
    verified="2026-11-12",
    notes="Macro-regional WEO Annex A tables; country-level grid anchors in Grids.* use REGIONAL_GRID_CARBON_ANCHORS and PATTERSON_US_AVG_GRID.",
)

PATTERSON_US_AVG_GRID = _lit(
    "prov:patterson-2021-us-grid",
    "Patterson et al. (2021), 'Carbon Emissions and Large Neural Network Training', Table 4 (US average grid anchor from EPA eGRID)",
    url="https://arxiv.org/abs/2104.10350",
    verified="2026-11-12",
    notes=(
        "Table 4 (GPT-3 column) uses 429 gCO2e/kWh (0.429 kg/kWh) as the US datacenter grid "
        "factor from EPA eGRID; PUE 1.12 and WUE 1.8 are paired reference hyperscale facility assumptions."
    ),
)

REGIONAL_GRID_CARBON_ANCHORS = _est(
    "prov:regional-grid-carbon-anchors",
    "Rounded regional electricity carbon-intensity reference anchors synthesized from Ember, EEA, EPA eGRID, and ML carbon-accounting literature (Lacoste et al. 2019; Luccioni et al. 2023)",
    notes=(
        "Pedagogical multi-year rounded reference anchors (Norway 10, Iceland 28, France 50, "
        "EU_Avg 270, Germany 385, Texas ERCOT 400, China_Avg 555, India_Avg 720, Poland 820 gCO2/kWh) "
        "paired with representative facility PUE/WUE tiers. Not single-year IEA WEO 2023 country tables "
        "(IEA WEO publishes macro-regions rather than individual European countries or ERCOT), and "
        "reflects ~2018-2022 reference levels rather than time-matched marginal or lifecycle factors."
    ),
    url="https://ember-energy.org/data/electricity-data-explorer/",
    verified="2026-11-12",
)

# --- Facility PUE anchors (one record per source; each tier cites its own) ---
UPTIME_PUE_2022 = Provenance(
    id="prov:uptime-pue-survey-2022",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Uptime Institute Global Data Center Survey 2022 (press release, 20 September 2022)",
    url="https://uptimeinstitute.com/about-ui/press-releases/2022-global-data-center-survey-reveals-strong-industry-growth",
    verified="2026-10-21",
    notes=(
        "Survey average across about 800 operators: \"The average annual power usage effectiveness (PUE) "
        "reported in 2022 was 1.55.\" (2021: 1.57). An industry average, not a best-case tier."
    ),
)

UPTIME_PUE_2023 = Provenance(
    id="prov:uptime-pue-survey-2023",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Uptime Institute, \"Large data centers are mostly more efficient, analysis confirms\" (7 February 2024)",
    url="https://journal.uptimeinstitute.com/large-data-centers-are-mostly-more-efficient-analysis-confirms/",
    verified="2026-10-21",
    notes=(
        "\"In 2023, industry average PUE stood at 1.58.\" Uptime adds that the industry average has "
        "stayed between 1.55 and 1.59 since about 2020. An industry average, not a legacy-facility tier."
    ),
)

NREL_ESIF_PUE = Provenance(
    id="prov:nrel-esif-hpc-datacenter-pue",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="NREL, Energy Systems Integration Facility 2015 Mid-Year Report (warm-water liquid-cooled HPC data center)",
    url="https://docs.nlr.gov/docs/fy15osti/64703.pdf",
    verified="2026-10-21",
    notes=(
        "\"The ultraefficient ESIF data center developed by Hewlett-Packard features a chiller-less design, "
        "warm-water liquid cooling, an annual average power usage effectiveness (PUE) of 1.06\". "
        "NREL (now NLR) later reports an annualized average of 1.036 for the same facility "
        "(https://www.nlr.gov/computational-science/hpc-data-center); this record holds the 1.06 figure."
    ),
)

MICROSOFT_DESIGN_PUE_2022 = Provenance(
    id="prov:microsoft-datacenter-design-pue-2022",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Microsoft Azure Blog, \"How Microsoft measures datacenter water and energy use to improve Azure Cloud sustainability\" (22 April 2022)",
    url="https://azure.microsoft.com/en-us/blog/how-microsoft-measures-datacenter-water-and-energy-use-to-improve-azure-cloud-sustainability/",
    verified="2026-10-21",
    notes=(
        "\"Our newest generation of datacenters have a design PUE of 1.12\". A design value, not a measured "
        "fleet average; the post describes outside-air and evaporative cooling for its sites but does not "
        "name the cooling method of that generation."
    ),
)

GOOGLE_FLEET_PUE = Provenance(
    id="prov:google-datacenter-fleet-pue",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Google Data Centers, Efficiency: fleet-wide trailing twelve-month (TTM) PUE",
    url="https://datacenters.google/efficiency/",
    verified="2026-10-21",
    notes=(
        "\"For Q4 2023, TTM PUE was 1.10 and quarterly PUE was 1.08.\" The fleet TTM PUE was 1.10 at Q4 of "
        "2019 through 2023 and 1.09 for 2024 and 2025 (\"a comprehensive trailing twelve-month (TTM) PUE "
        "of 1.09 across all our large-scale data centers\")."
    ),
)

LBNL_SMALL_SERVER_ROOMS_2013 = _lit(
    "prov:lbnl-small-server-rooms-2013",
    "Cheung, Greenberg, Mahdavi et al., Energy Efficiency in Small Server Rooms, LBNL final project report "
    "for the California Energy Commission (PIER), April 2013, Table 4",
    url="https://datacenters.lbl.gov/sites/default/files/SmallServerRooms_Final%20Report_0.pdf",
    verified="2026-10-21",
    notes=(
        "Table 4 (PUE Breakdown) gives PUE 2.1, 1.8, 1.5 and 2.1 for Stanford 333 Bonair Siding, Stanford "
        "Alumni Center, LBNL 90-2094 and City of Walnut Creek. The 1.5 room (LBNL 90-2094, 10.4 kW total "
        "load) is cooled by three window-mounted units."
    ),
)

CLUSTER_TIER_CONVENTIONS = _conv(
    "prov:cluster-tier-convention",
    "MLSysIM reference cluster tiers (256 / 2k / 8k / 100k GPUs)",
)

KEMPNER_AI_CLUSTER_H100 = _ds(
    "prov:kempner-ai-cluster-h100",
    "Kempner Institute Computing Handbook, Overview of Cluster - H100 partition specs",
    "https://handbook.eng.kempnerinstitute.harvard.edu/s1_high_performance_computing/kempner_cluster/overview_of_kempner_cluster.html",
    verified="2026-06-01",
    notes="H100 partition: 384 H100 80GB GPUs, 24 servers per rack, 4 GPUs per server, four H100 racks.",
)

# --- Real-world case-study / workload scale anchors (Scenarios registry) ---
REFERENCE_WORKLOAD_SCALE = Provenance(
    id="prov:reference-workload-scale",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative real-world scale anchors (Gmail volume, Google searches, Waymo sensor rate) for order-of-magnitude intuition",
    verified="2026-03-06",
)
TINYML_ANOMALY_CASE = _lit(
    "prov:tinyml-anomaly-case",
    "Banbury et al. (2021), 'MLPerf Tiny Benchmark' (arXiv:2106.07597), Anomaly Detection reference benchmark",
    url="https://arxiv.org/abs/2106.07597",
    verified="2026-12-11",
    notes=(
        "ToyADMOS autoencoder. Banbury et al. report 0.86 AUC after quantization against "
        "a 0.85 target. The ARM mbed OS example (10.4 ms and 516 uJ per inference) is "
        "from V. J. Reddi, Tiny Machine Learning (2022), slide 61, "
        "https://chips-compilers-mlsys-22.github.io/assets/slides/TinyML%20%40%20Chips%20%26%20Compilers.pdf#page=61"
    ),
)
CLINICAL_IMAGING_WORKFLOW_ANCHORS = Provenance(
    id="prov:clinical-imaging-workflow-anchors",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Clinical imaging workflow anchors for rural-clinic bandwidth and edge-deployment examples",
    verified="2026-06-01",
)
OURA_SLEEP_STAGE_STUDY = _lit(
    "prov:oura-sleep-stage-study",
    "Altini and Kinnunen (2021), \"The Promise of Sleep: A Multi-Sensor Approach for Accurate Sleep Stage Detection Using the Oura Ring\"",
    url="https://doi.org/10.3390/s21134302",
    verified="2026-06-03",
)
ENERGY_SCALE_ANCHORS = Provenance(
    id="prov:energy-scale-anchors",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Everyday energy-scale comparison anchors (smartphone charge ~40 kJ, boiling a cup of water ~100 kJ, US household electricity ~10.7 MWh/year) for order-of-magnitude intuition about ML energy",
    verified="2026-03-06",
)
MOBILE_DEVICE_ANCHORS = Provenance(
    id="prov:mobile-device-anchors",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Mobile/edge device reference figures (flagship phone battery ~15 Wh / 3000 mAh @ 3.7 V, mobile NPU power 3-4 W, object-detector ~2 W) for on-device ML intuition",
    verified="2026-03-06",
)
EDGE_DEVICE_SPECTRUM_ANCHORS = _est(
    "prov:edge-device-spectrum-anchors",
    "Representative edge-device spectrum anchors for on-device learning heterogeneity examples",
    notes="Pedagogical class endpoints spanning microcontroller/tiny-sensor and flagship-mobile envelopes; not a single SKU specification.",
    verified="2026-06-04",
)
EDGE_ADAPTATION_TIER_PROFILE = _est(
    "prov:edge-adaptation-tier-profile",
    "Reference edge adaptation tier profile",
    notes=(
        "Reusable device-tier, wearable, and fleet-mix assumptions for on-device "
        "learning examples. These are pedagogical deployment-profile anchors, "
        "not a claim about one production fleet."
    ),
    verified="2026-06-04",
)

# --- Hardware technology-class facts (Hardware.Tech) ---
OCONNOR_FGDRAM_2017 = _lit(
    "prov:oconnor-fgdram-2017",
    "O'Connor et al. (2017), Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems, MICRO-50 (Section 1, Figure 1b)",
    url="https://research.nvidia.com/publication/2017-10_fine-grained-dram-energy-efficient-dram-extreme-bandwidth-systems",
    verified="2026-10-15",
    notes="'The energy to access a bit in HBM2 is approximately 3.97 pJ/bit' (activation + on-die data movement + I/O).",
)
HOROWITZ_ENERGY = _lit(
    "prov:horowitz-2014",
    "Horowitz (2014), \"Computing's Energy Problem (and what we can do about it)\", ISSCC — 45 nm per-operation/per-byte energies",
    url="https://ieeexplore.ieee.org/document/6757323",
)
# The 640 pJ 32-bit DRAM read is from the energy table of Horowitz's ISSCC 2014
# keynote (45 nm), reproduced as Figure 1 of Han et al. (2015); the ISSCC paper
# text itself gives 1.3-2.6 nJ per 64-bit access.
HOROWITZ_ENERGY_TABLE_DRAM = _lit(
    "prov:horowitz-2014-energy-table-dram",
    "Horowitz (2014) ISSCC keynote 45 nm energy table, 32-bit DRAM read 640 pJ, as reproduced in Han et al. (2015), Learning both Weights and Connections, Figure 1",
    url="https://arxiv.org/abs/1506.02626",
    verified="2026-12-24",
    notes="640 pJ per 32-bit read; 160 pJ/B = 640 pJ / 4 B. The ISSCC 2014 paper text gives 1.3-2.6 nJ per 64-bit access (163-325 pJ/B).",
)
ON_CHIP_MEMORY_ACCESS_ENERGY_ANCHORS = Provenance(
    id="prov:on-chip-memory-access-energy-anchors",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="MLSysIM illustrative register, L1, and L2 access-energy anchors",
    verified="2026-08-11",
    url="https://osmarks.net/assets/misc/2014-horowitz-2.pdf",
    notes=(
        "MLSysIM assumes these access energies. They have no published source. "
        "Horowitz (2014), ISSCC slide 32, gives 64-bit cache energies of 10 pJ for 8 KB and "
        "20 pJ for 32 KB (20 and 40 times L1), and 100 pJ for 1 MB (50 times L2). "
        "The instruction breakdown gives 25 pJ for the instruction cache (50 times L1) "
        "and 6 pJ for the register file (60 times Register). These ratios compare printed amounts. "
        "MLSysIM leaves cache size and access width unspecified. The breakdown leaves the "
        "number of register accesses unspecified."
    ),
)
MEMORY_LATENCY_HIERARCHY = _conv(
    "prov:memory-latency-hierarchy",
    "MLSysIM memory/interconnect access-latency hierarchy (order-of-magnitude class figures)",
)
STORAGE_TIER_CONVENTIONS = _conv(
    "prov:storage-tier-conventions",
    "Generic storage/memory bandwidth tiers (NVMe Gen3/4/5, DDR, host DRAM) from vendor datasheet ranges",
)
CXL_PCIE_GEN5_BW = Provenance(
    id="prov:cxl-pcie-gen5-x16-bw-derived",
    kind=ProvenanceKind.DERIVED,
    ref="Reference CXL memory tier over PCIe Gen5 x16 -> 64 GB/s",
    notes="Teaching anchor for a CXL 3.x memory-expansion link using the same byte-rate convention as the H100 PCIe Gen5 x16 profile.",
    verified="2026-06-03",
)
STORAGE_ACCESS_PATH_REFERENCE = _conv(
    "prov:storage-access-path-reference",
    "Reference GPU-storage access-path latencies for traditional CPU-mediated I/O and GPU Direct Storage bypass paths",
)
FRAMEWORK_RUNTIME_OVERHEAD_REFERENCE = _conv(
    "prov:framework-runtime-overhead-reference",
    "Reference framework/runtime overhead latencies for dispatch, kernel launch, and tiny memory-access operations",
)

RELIABILITY_MTTF_LITERATURE = _lit(
    "prov:reliability-mttf-literature",
    "Kokolis et al. (2025, HPCA); Zu et al. (2024, NSDI); Barroso et al. (2018) — order-of-magnitude steady-state MTTF",
    url="https://doi.org/10.1109/hpca61900.2025.00096",
)

ILLUSTRATIVE_IOWA_CARBON = Provenance(
    id="prov:illustrative-iowa-carbon",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative high-carbon US grid contrast (not IEA country average)",
    verified="2026-03-06",
)

HYDRO_QUEBEC_GRID = _est(
    "prov:hydro-quebec-grid",
    "Lacoste et al. (2019), 'Quantifying the Carbon Emissions of Machine Learning' (ML CO2 Impact, Canada-Quebec anchor) and Hydro-Québec electricity mix",
    notes=(
        "20 gCO2e/kWh is the rounded Quebec hydroelectric grid anchor used in ML carbon-accounting "
        "tools (Lacoste et al. 2019, ca-east); Hydro-Québec reports ~1.7 gCO2e/kWh direct operational "
        "emissions and ~34.5 gCO2e/kWh ISO 14067 lifecycle emissions. PUE 1.06 and WUE 0.0 are reference "
        "free/liquid-cooled facility assumptions."
    ),
    url="https://arxiv.org/abs/1910.09700",
    verified="2026-11-12",
)

# --- Cloud accelerators ---









GOOGLE_TPU_V5P = _ds(
    "prov:google-tpu-v5p",
    "Google Cloud TPU v5p documentation",
    "https://cloud.google.com/tpu/docs/v5p",
)





# --- Workstation / mobile / edge / tiny ---






# Embodied platforms (Embodied.*). A record is DATASHEET only when every
# numeric field on its registry entry was checked against the linked source;
# otherwise it is ESTIMATE, keeps the real spec URL, and its notes name the
# fields that are verified and the fields that are MLSysIM estimates.
BOSTON_DYNAMICS_SPOT = _est(
    "prov:boston-dynamics-spot",
    "Boston Dynamics Spot SDK documentation, About Spot (robot specifications table)",
    notes=(
        "Verified: 12 degrees of freedom, 1.6 m/s maximum speed, 14 kg maximum "
        "payload. The SDK table and the Spot + Spot Arm Information for Use v1.0 "
        "list net weight 32.5 kg; the current product page "
        "(bostondynamics.com/products/spot) lists 33.8 kg with battery. The "
        "registry stores 32.5 kg. Unsourced MLSysIM estimates: 1000 Hz "
        "control_frequency, 2.0 m/s^2 max_acceleration, and 400 W nominal_power "
        "(the SDK lists 400 W charger power and a 605 Wh battery with 90 minute "
        "typical runtime, about 400 W average draw, but no power rating). The "
        "transmission description and Jetson AGX Orin compute_soc are not from "
        "Boston Dynamics documentation."
    ),
    url="https://dev.bostondynamics.com/docs/concepts/about_spot.html",
    verified="2026-09-15",
)

BOSTON_DYNAMICS_ATLAS = _est(
    "prov:boston-dynamics-atlas",
    "Boston Dynamics Atlas (hydraulic) product page, Internet Archive capture of 2022-05-30",
    notes=(
        "The stored values describe the retired hydraulic Atlas. Verified "
        "against the archived page: 89 kg weight, 28 hydraulic joints, 2.5 m/s "
        "speed (1.5 m height). Unsourced MLSysIM estimates: 11 kg "
        "payload_capacity, 5.0 m/s^2 max_acceleration, 1000 Hz "
        "control_frequency, 1500 W nominal_power, the electric QDD half of the "
        "transmission description, and the Jetson AGX Orin compute_soc. The "
        "live bostondynamics.com/atlas page now describes the electric Atlas "
        "(90 kg, 56 degrees of freedom, 50 kg instant and 30 kg sustained lift, "
        "4 hour battery), which these values do not represent."
    ),
    url="https://web.archive.org/web/20220530005139/https://www.bostondynamics.com/atlas",
    verified="2026-09-15",
)

FRANKA_FER_CONTROL_LIMITS = _ds(
    "prov:franka-fer-control-limits",
    "Franka Robotics documentation, Robot and interface specifications: 'Limits for "
    "Franka Emika Robot (FER)' and the Panda Denavit-Hartenberg parameters",
    "https://github.com/frankaemika/docs/blob/master/source/robot_specifications.rst",
    verified="2026-09-29",
    notes=(
        "Joint limits from source/control-parameters-joint-fer.csv (master, "
        "checked 2026-09-29): velocity 2.1750 rad/s on joints 1-4 and 2.6100 on "
        "5-7; acceleration 15, 7.5, 10, 12.5, 15, 20, 20 rad/s^2; jerk 7500, "
        "3750, 5000, 6250, 7500, 10000, 10000 rad/s^3; torque rate 1000 Nm/s on "
        "every joint. FER Cartesian translation velocity 1.7 m/s and acceleration 13.0 m/s^2 (FER Cartesian-space limits table, re-read 2026-10-19). DH d3 = 0.316 m "
        "and d5 = 0.384 m: the current page labels the table for FR3; the Panda "
        "label with d3 = 0.316 m is in earlier revisions of the docs (commits "
        "6346f562cc and 7a46004875, control_parameters.rst). Rendered site: "
        "https://frankarobotics.github.io/docs."
    ),
)

FRANKA_RESEARCH_3 = _ds(
    "prov:franka-research-3-datasheet",
    "Franka Robotics, Franka Research 3 datasheet, document R02212, release 2.3 (October 2025)",
    "https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.3_EN.pdf",
    verified="2026-12-27",
    notes=(
        "Arm v2.1: 7 degrees of freedom, rated payload 3 kg, weight about 18.3 kg, joint torque "
        "limits 87 Nm (A1-A4) and 12 Nm (A5-A7), Cartesian velocity up to 2 m/s at the TCP. The "
        "1 kHz control rate is from the Franka Control Interface documentation, "
        "https://frankarobotics.github.io/docs/overview.html."
    ),
)

FRANKA_FER_STOPPING_TIMES = _ds(
    "prov:franka-fer-handbook-stopping",
    "Franka Emika Robot Instruction Handbook (October 2021), 'Stopping time and "
    "distance', p. 85, measured per EN ISO 10218-1 Annex B",
    "https://www.generationrobots.com/media/franka-emika-robot-handbook.pdf",
    verified="2026-10-19",
    notes=(
        "Quoted: 'Under absolute worst case conditions (e.g. maximum payload of "
        "3 kg and maximum velocity), the stopping distance for the Arm's main "
        "axes (i.e. A1, A3, A5, A7) is 141.71 deg (by cutting 110/230 V) and "
        "116.5 deg (by cutting 48 V), and the stopping time is 652 ms "
        "(110/230 V) and 552 ms (48 V).' The registry stores the 48 V figure, "
        "the cut a permission path makes on the arm supply. The handbook gives "
        "stopping in joint angle and time only; a Cartesian deceleration must "
        "be derived by the consumer and stated as such."
    ),
)

FRANKA_EMIKA_PANDA = _ds(
    "prov:franka-emika-panda",
    "Franka Emika Panda datasheet (May 2018) and Robot Instruction Handbook (October 2021)",
    "https://www.generationrobots.com/media/panda-franka-emika-datasheet.pdf",
    verified="2026-09-15",
    notes=(
        "Datasheet (reseller-hosted copy of the Franka Emika PDF): 7 DOF, 3 kg "
        "payload, 855 mm reach, torque sensors in all 7 axes, up to 2 m/s "
        "end-effector speed, arm weight about 18 kg, controller power "
        "consumption about 300 W average and 600 W maximum. The May 2019 "
        "datasheet revision lists 1 kHz control. The handbook "
        "(generationrobots.com/media/franka-emika-robot-handbook.pdf) lists "
        "87 Nm repeatable peak torque on axes 1 to 4 and 12 Nm on axes 5 to 7; "
        "max_torque stores the 87 Nm limit. The harmonic-drive transmission "
        "description and Jetson AGX Orin compute_soc are not from Franka "
        "documentation."
    ),
)

DJI_MATRICE_350_RTK = _est(
    "prov:dji-matrice-350-rtk",
    "DJI Matrice 350 RTK specifications page",
    notes=(
        "Verified: weight with two TB65 batteries about 6.47 kg, max takeoff "
        "weight 9.2 kg, max horizontal speed 23 m/s, max flight time 55 minutes. "
        "payload_capacity 2.7 kg is derived as takeoff weight minus aircraft "
        "weight (9.2 - 6.47 = 2.73 kg); DJI lists a single-gimbal max payload of "
        "960 g. Unsourced MLSysIM estimates: 6.0 m/s^2 max_acceleration, 400 Hz "
        "control_frequency, 1000 W nominal_power. The Jetson Orin Nano "
        "compute_soc is not a DJI component."
    ),
    url="https://enterprise.dji.com/matrice-350-rtk/specs",
    verified="2026-09-15",
)

INDUSTRIAL_AMR = _est(
    "prov:industrial-amr-ansi-itsdf",
    "Representative industrial logistics AMR class profile (not a single product)",
    notes=(
        "No accessible source was found for these values: 150 kg mass, 500 kg "
        "payload_capacity, 1.8 m/s max_velocity, 2.5 m/s^2 max_acceleration, "
        "100 Hz control_frequency, 500 W nominal_power, Jetson AGX Orin "
        "compute_soc. ANSI/ITSDF B56.5 and ISO 3691-4 are safety standards for "
        "driverless industrial trucks, not product specifications; their texts "
        "are paywalled and were not checked."
    ),
    verified="2026-09-15",
)

WAREHOUSE_AMR = _est(
    "prov:warehouse-amr-300kg",
    "Representative warehouse fulfillment AMR class profile (300 kg gross mass)",
    notes=(
        "300 kg mass and 1.5 m/s max velocity are class-profile values. The 2.0 m/s^2 "
        "max_acceleration is the illustrative credible loaded deceleration that the "
        "stopping budget adopts; it is not measured. It is checked against the traction, "
        "drive-torque, and tip-over ceilings by calc_braking_limits with the machine's "
        "sourced hub-motor drive (ZLTECH_ZLLG10ASM800); the tip-over ceiling needs a "
        "measured center of gravity."
    ),
    verified="2026-09-28",
)

HEAVY_AMR = _est(
    "prov:heavy-amr-250kg",
    "Representative heavy industrial logistics AMR class profile (250 kg mass)",
    notes="250 kg mass, 1.8 m/s cruise velocity, 2.0 m/s^2 braking deceleration.",
    verified="2026-09-18",
)

# OpenVLA intent-model latency on the Jetson AGX Orin.
JETSON_AI_LAB_OPENVLA_ORIN = _lit(
    "prov:jetson-ai-lab-openvla-orin",
    "Franklin, D., NVIDIA Jetson AI Lab, 'OpenVLA' tutorial (2024): OpenVLA-7B "
    "quantization results on Jetson AGX Orin 64GB, JetPack 6",
    url="https://www.jetson-ai-lab.com/archive/openvla.html",
    verified="2026-09-28",
    notes=(
        "Measured mean per-frame latency over 10 BridgeData V2 episodes: FP16 "
        "(HuggingFace backend) 840 ms / 1.19 FPS / 95.3% NRMSE accuracy; FP8 "
        "(MLC q8f16_ft) 471 ms / 2.12 FPS / 95.2%; INT4 (MLC q4f16_ft) 336 ms / "
        "2.97 FPS / 90.1%. Single 224x224 image, ~275 image tokens plus the text "
        "prompt, 7 autoregressive action tokens; vision encoders in FP16 TensorRT. "
        "Archived page; first published August 2024 (repository history)."
    ),
)

# Warehouse mobile manipulator.
WAREHOUSE_MOBILE_MANIPULATOR = _est(
    "prov:warehouse-mobile-manipulator",
    "Representative warehouse mobile manipulator: WarehouseAMR base, Panda arm, "
    "Jetson AGX Orin application processor, lockstep safety MCU",
    notes=(
        "Composite of existing registry entries; component values carry their own "
        "records. Illustrative or chosen here: 50 kg tote-rack capacity, 1.00 m "
        "footprint width, 1 kHz permission loop, 20 kHz current loop, 1 ms EtherCAT "
        "cycle, 9 servo axes, 2 Hz intent model (latency computed, see "
        "JETSON_AI_LAB_OPENVLA_ORIN), 20 Hz / 40 ms ACT chunk policy, "
        "25 ms setpoint period (two per 50 ms renewal), chunk horizon 16, 0.70 sustained DRAM efficiency, "
        "1.0 m/s free-space TCP limit. The WarehouseAMR record calls 300 kg gross, so "
        "the loaded mass is an upper bound."
        " Control rail: 24 V nominal is a design choice; the 21.5 V depleted-battery "
        "voltage, 60 mOhm shared harness resistance, and 18.0 V point-of-load "
        "regulator dropout are illustrative."
        " Permission-path rail isolated and held up (round-3 D15): isolated from the "
        "application processor's supply and held up by a supercapacitor store behind "
        "an ideal-diode controller, feeding the safety MCU, drive-logic and gate-driver "
        "supplies, encoder interfaces, and all spring-brake coils. The 2.0 s hold-up is "
        "a design choice; the 70 W permission-path load and the 30-80 ms spring-brake "
        "engage window are illustrative. The permission loads are assumed to share the "
        "18.0 V regulator dropout."
        " Drive bus and drivetrain: the wheel drives, arm drives, and a "
        "48-to-24 V converter share a 48 V-class drive bus whose pack envelope "
        "(54 / 47.7 / 42 V) comes from MIR250_BATTERY; the converter's 33 V lockout, "
        "67.2 V input maximum, and 91 percent efficiency come from MEANWELL_DDR240; the "
        "60 mOhm source resistance is illustrative (needs a measured value); the 60 V "
        "chopper clamp and 100 V switch rating are design choices. The driven wheels are "
        "ZLTECH_ZLLG10ASM800 hub motors with the current limit chosen at the motor's "
        "25 A peak. Loaded center-of-gravity height, its distance to the leading support, "
        "and the driven wheels' load share need source (corner-scale or tilt measurement)."
        " The 24 V control-rail fields describe a 24 V "
        "shared rail; in the 48 V architecture they describe the permission-rail store "
        "(charged to 21.5 V, discharging to the 18 V regulator dropout)."
    ),
    verified="2026-09-28",
)

WAREHOUSE_AISLE_SCENARIO = _est(
    "prov:warehouse-aisle-scenario",
    "Illustrative warehouse aisle site scenario: delay, clearance, friction, contact, "
    "and conveyor budget terms for the warehouse mobile manipulator",
    notes=(
        "No row is measured. Clearances, delays, friction coefficients, latch, "
        "conveyor, coworker-contact, and remote-takeover times are illustrative; the "
        "lease, margin, aisle speed, heartbeat, enforcer deadline, handover speed, and "
        "the slow-down speeds before a takeover request are design choices. The human "
        "approach speed carries ISO_13855_APPROACH_SPEED."
        " The 70 A coincident control-rail transient (inference burst plus drive "
        "motors on the door threshold) is illustrative."
    ),
    verified="2026-09-21",
)

LOCKSTEP_SAFETY_MCU_REFERENCE = _est(
    "prov:lockstep-safety-mcu-reference",
    "Reference-class dual-core lockstep real-time MCU (200–400 MHz class)",
    notes=(
        "Not a single product. 400 MHz x 2 FLOP/cycle peak, 4 MiB on-chip flash, "
        "1 MiB tightly coupled SRAM, about 1 W; values are representative of the "
        "class, not a datasheet."
        " The registry clock_rate (400 MHz) is the upper end of the class."
    ),
    verified="2026-09-21",
)

ISO_13855_APPROACH_SPEED = _ds(
    "prov:iso-13855-approach-speed",
    "ISO 13855:2024 walking approach speed K = 1600 mm/s, applied over the whole "
    "stopping time T in S = K*T + C",
    "https://www.iso.org/standard/80590.html",
    verified="2026-09-29",
    notes=(
        "ISO 13855:2024 (Safety of machinery: positioning of safeguards with respect "
        "to the approach of the human body), third edition, published 2024-11; it "
        "replaced ISO 13855:2010 (iso.org/standard/42845), withdrawn 2024-11-22 "
        "(both iso.org pages read via 2025 Wayback captures, 2026-09-29). The "
        "1600 mm/s value was checked against secondary sources quoting the 2010 "
        "edition. Carry-forward note: the 2024 abstract says its approach-speed "
        "values are 'time tested and proven in practical experience', which indicates "
        "K = 1600 mm/s carries forward, but the value has not been read from the "
        "2024 text (paywalled); confirm before print."
    ),
)

ISO_TS_15066_HAND_BODY_MODEL = _ds(
    "prov:iso-ts-15066-hand-body-model",
    "ISO/TS 15066:2016 Annex A body model, hand and fingers: effective mass "
    "m_H = 0.6 kg, effective spring constant k_H = 75 N/mm",
    "https://arxiv.org/abs/2203.02706",
    verified="2026-09-29",
    notes=(
        "ISO/TS 15066:2016 (Robots and robotic devices: collaborative robots), "
        "Annex A. ISO 10218-2:2025 incorporates the collaborative-application "
        "requirements formerly published as ISO/TS 15066; ISO/TS 15066:2016 itself "
        "remains published and is under revision. The standard is paywalled; the values were checked against "
        "Kirschner, Mansfeld, Abdolshah, and Haddadin, 'ISO/TS 15066: How "
        "Different Interpretations Affect Risk Assessment' (arXiv:2203.02706, "
        "2022), which reproduces TS Appendix A (hand m_h = 0.6 kg, "
        "k = 75 N/mm; back m_h = 40 kg, k = 35 N/mm) and its transient-contact "
        "model F = v*sqrt(mu*k), mu = (1/m_r + 1/m_h)^-1 (eqs. 1-2)."
    ),
)

# --- Human takeover response times ---
CARD_MORAN_NEWELL_MHP = _lit(
    "prov:card-moran-newell-1983-mhp",
    "Card, S. K., Moran, T. P., and Newell, A., The Psychology of Human-Computer "
    "Interaction, Lawrence Erlbaum Associates (1983); CRC Press reprint 2018, "
    "DOI 10.1201/9780203736166. Model Human Processor cycle times.",
    url="https://doi.org/10.1201/9780203736166",
    verified="2026-09-28",
    notes=(
        "Processor cycle times, nominal [range]: perceptual 100 [50-200] ms, cognitive "
        "70 [25-170] ms, motor 70 [30-100] ms; a simple reaction takes one cycle of each, "
        "240 ms nominal and 470 ms with every processor at its slow bound. Values checked "
        "against Jastrzembski and Charness (2007), PMC4591021, which quotes the 1983 "
        "parameters. The ranges bracket the model, not a percentile of a measured "
        "population. Applies to an attending person responding to an expected stimulus."
    ),
)

GREEN_2000_PERCEPTION_BRAKE = _lit(
    "prov:green-2000-perception-brake",
    "Green, M., '\"How long does it take to stop?\" Methodological analysis of driver "
    "perception-brake times', Transportation Human Factors 2(3):195-216 (2000), "
    "DOI 10.1207/STHF0203_1",
    url="https://doi.org/10.1207/STHF0203_1",
    verified="2026-09-28",
    notes=(
        "Abstract (Crossref and TRID record): a driver fully aware of the time and place "
        "of the brake signal detects it and moves the foot to the brake in about "
        "0.70-0.75 s; an unexpected but common signal (lead-car brake lights) takes about "
        "1.25 s; a surprise event about 1.5 s. Expectation changes the time by about a "
        "factor of two. The registry uses 0.75 s, the upper end of the expected range. "
        "These are typical values synthesized from many data sets, not percentiles."
    ),
)

ZHANG_2019_TAKEOVER_META = _lit(
    "prov:zhang-2019-takeover-meta-analysis",
    "Zhang, B., de Winter, J., Varotto, S., Happee, R., and Martens, M., 'Determinants "
    "of take-over time from automated driving: A meta-analysis of 129 studies', "
    "Transportation Research Part F 64:285-307 (2019), DOI 10.1016/j.trf.2019.04.020; "
    "supplementary data DOI 10.4121/uuid:75c28abe-6559-4273-85f4-927e969c1c59 (CC0)",
    url="https://doi.org/10.1016/j.trf.2019.04.020",
    verified="2026-09-28",
    notes=(
        "Paper, section 3.1: mean take-over time (TOT) across 520 conditions of 129 "
        "studies ranged 0.69-19.79 s; the average mean TOT was 2.72 s (SD 1.45), and the "
        "distribution of mean TOTs is right-skewed. Section 3.3: mean and SD of TOT "
        "correlate at r = 0.82 (n = 397). Percentiles computed here from the 520 MTOT "
        "values in the supplementary mastersheet.xlsx (observed-value, inverted-CDF "
        "percentiles): p50 2.37 s, p90 4.33 s, p99 7.0 s; the same file reproduces "
        "2.72 s mean and 1.45 s SD. These are percentiles of condition means, not of "
        "individual responses: the individual tail within a condition is longer (the "
        "file's SD rises about 0.39 s per second of mean). Take-over is measured from "
        "the take-over request to the driver's first input."
    ),
)

SCHIMPE_2022_TELEOP_G2G = _lit(
    "prov:schimpe-2022-teleop-glass-to-glass",
    "Schimpe, A., Feiler, J., Hoffmann, S., Majstorovic, D., and Diermeyer, F., 'Open "
    "Source Software for Teleoperated Driving', 2022 International Conference on "
    "Connected Vehicle and Expo (ICCVE), pp. 1-6, DOI 10.1109/ICCVE52871.2022.9742859",
    url="https://arxiv.org/abs/2109.11252",
    verified="2026-09-28",
    notes=(
        "Measured glass-to-glass latency of a 40 Hz, 520p video feed sent over a wired "
        "connection and shown on a 144 Hz monitor: about 104 ms. The same stack on a "
        "Jetson TX2 RC car at 15 Hz measured 241 ms. The wired figure is a best case; a "
        "site's wireless console link needs its own measurement."
    ),
)

AUTONOMOUS_VEHICLE_ROBOTAXI = _est(
    "prov:autonomous-vehicle-robotaxi",
    "Representative Level 4 robotaxi class profile (not a single vehicle)",
    notes=(
        "No accessible source was found for these values: 2200 kg mass, "
        "33.3 m/s (120 km/h) max_velocity, 4.0 m/s^2 max_acceleration, 100 Hz "
        "control_frequency, 2500 W nominal_power. The DRIVE Thor compute_soc "
        "carries its own NVIDIA_DRIVE_THOR record."
    ),
    verified="2026-09-15",
)

UNITREE_H1_HUMANOID = _est(
    "prov:unitree-h1-humanoid",
    "Unitree H1 product page and parameter table",
    notes=(
        "Verified: about 47 kg, 3.3 m/s moving speed, 360 N*m maximum joint "
        "torque (knee), M107 joint motors. The page lists 5 degrees of freedom "
        "per leg and 4 per arm, 18 in total. Standard compute "
        "is an Intel Core i5 plus Core i7 with Orin NX optional, not the stored "
        "Jetson AGX Orin. Unsourced MLSysIM estimates: 30 kg payload_capacity "
        "(no H1 payload is listed), 1000 Hz control_frequency, 800 W "
        "nominal_power (the page lists an 864 Wh battery but no power rating)."
    ),
    url="https://www.unitree.com/h1/",
    verified="2026-09-15",
)

UNITREE_H1_COM_HEIGHT_ESTIMATE = _est(
    "prov:unitree-h1-com-height-estimate",
    "Unitree H1 standing center-of-mass height (MLSysIM estimate, not a datasheet value)",
    notes=(
        "Illustrative estimate, 0.9 m. The Unitree H1 product page (checked "
        "2026-09-29) lists a height of about 180 cm and thigh and calf lengths "
        "of 400 mm each, but states no center-of-mass height. 0.9 m places the "
        "CoM near hip height, about half the stature, the usual inverted-pendulum "
        "height for an adult-scale biped. Replace with a value computed from the "
        "vendor URDF link masses or a measured CoM if one is published."
    ),
    url="https://www.unitree.com/h1/",
    verified="2026-09-29",
)

UBER_ATG_VOLVO_XC90 = _lit(
    "prov:uber-atg-volvo-xc90",
    "NTSB Highway Accident Report: Collision Between a Self-Driving Car and a Pedestrian, Tempe, Arizona, March 18, 2018 (NTSB/HAR-19/03)",
    url="https://www.ntsb.gov/investigations/AccidentReports/Reports/HAR1903.pdf",
    verified="2026-09-18",
    notes="Modified 2017 Volvo XC90 test vehicle operated by Uber ATG. NTSB reported one-second action suppression after hazard recognition at T-1.2 s; 8.0 m/s^2 braking deceleration is an illustrative assumption.",
)

ALOHA_BIMANUAL_MANIPULATOR = _lit(
    "prov:aloha-bimanual-manipulator",
    "Zhao et al. (2023), Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
    url="https://arxiv.org/abs/2304.13705",
    verified="2026-09-18",
    notes="ALOHA dual ViperX 300 6-DOF arms with leader-follower teleoperation, 50 Hz control loop, 14 total DOFs.",
)

DED_MELT_POOL_PROCESS = _est(
    "prov:ded-melt-pool-process",
    "Representative laser directed energy deposition (DED) additive manufacturing testbed",
    verified="2026-09-18",
    notes="High-speed coaxially monitored melt pool process with 1000 Hz closed-loop control.",
)

SONY_IMX477 = _ds(
    "prov:sony-imx477",
    "Sony IMX477 Diagonal 7.857 mm (Type 1/2.3) 12.3MP CMOS Image Sensor Datasheet",
    "https://www.sony-semicon.com/files/62/pdf/p-13_IMX477-AACK_Flyer.pdf",
    verified="2026-09-18",
    notes="Full-resolution 4056x3040 at 60 fps uses the flyer-supported four-lane, 10-bit CSI-2 mode (up to 2.1 Gbps/lane). Pipeline stage delays beyond exposure/readout are illustrative assumptions.",
)

SONY_IMX296 = _ds(
    "prov:sony-imx296",
    "Sony IMX296LLR/LQR Diagonal 6.3 mm (Type 1/2.9) 1.58MP Global Shutter CMOS Sensor",
    "https://www.sony-semicon.com",
    verified="2026-09-18",
    notes="Global shutter CMOS sensor with 1440x1080 resolution, 60.3 frames/s maximum on one CSI-2 lane. The link is the maker's home page, not the flyer. Sony's flyer states no readout time; nominal_latency is an MLSysIM estimate.",
)

INTEL_REALSENSE_D435I = _ds(
    "prov:intel-realsense-d435i",
    "RealSense D400 Series Product Family Datasheet, revision 023 (March 2026), D435/D435i",
    "https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf",
    verified="2026-09-29",
    notes=(
        "Active IR stereo depth camera with integrated IMU, 90 fps depth stream. "
        "Table 3-49: the D435/D435i uses the D430 depth module (wide imagers) and "
        "an OV2740 color sensor. Table 3-18: OV2740 is rolling shutter, 1920x1080. "
        "The wide left/right imagers (OV9282) are global shutter. shutter_type "
        "describes the color stream; depth_shutter_type the depth imagers. "
        "nominal_latency and nominal_power are not from this datasheet."
    ),
)

OUSTER_OS1_64 = _ds(
    "prov:ouster-os1-64",
    "Ouster OS1 Mid-Range High-Resolution Imaging Lidar Datasheet, hardware Rev7.0, firmware 3.1.x",
    "https://data.ouster.io/downloads/datasheets/datasheet-rev7-v3p1-os1.pdf",
    verified="2026-09-29",
    notes=(
        "64-channel digital LiDAR, 10 or 20 Hz rotation. Range precision 0.5-3 cm "
        "(1 sigma, beyond 1 m, 1024 @ 10 Hz); range accuracy +/-2.5 cm Lambertian; "
        "data latency < 10 ms (stored as nominal_latency); PTP / gPTP / PPS "
        "accuracy < 1 ms; internal clock 10 ppm drift; power 14-20 W; laser "
        "wavelength 865 nm, Class 1 eye-safe per IEC/EN 60825-1:2014 (re-read "
        "2026-09-29). The Rev7 "
        "sheet gives range as 170 m (80 percent target) and 90 m (10 percent); max_range "
        "stores the 90 m figure. nominal_power 18 W sits in the 14-20 W band."
    ),
)

BOSCH_BMI088 = _ds(
    "prov:bosch-bmi088",
    "Bosch Sensortec BMI088 Data Sheet, document BST-BMI088-DS000-19, revision 1.9 (January 2024)",
    "https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi088-ds001.pdf",
    verified="2026-09-29",
    notes=(
        "Automotive and robotics grade 6-DoF IMU with 1000 Hz gyroscope and 1600 Hz "
        "accelerometer update rates. Typical values read from the PDF 2026-09-29: "
        "Table 4 (accelerometer) output noise density 160 ug/sqrt(Hz) on X and Y "
        "(190 on Z), zero-g offset 20 mg (nominal supplies, 25 C, +/-6 g range); "
        "Table 5 (gyroscope) zero-rate offset +/-1 deg/s (25 C, offset cancellation "
        "off), output noise 0.1 deg/s rms at 47 Hz bandwidth (0.014 deg/s/sqrt(Hz)). "
        "Bias instability and angle random walk are not given."
    ),
)

KEYENCE_SZ_V32 = _ds(
    "prov:keyence-sz-v32",
    "Keyence SZ-V Series Safety Laser Scanner, specifications (SZ-V32)",
    "https://www.keyence.com/products/safety/laser-scanner/sz-v/specs/",
    verified="2026-09-29",
    notes=(
        "Representative certified AMR safety scanner, not the only choice. Read "
        "2026-09-29: IEC 61496-3 Type 3 AOPDDR; EN ISO 13849-1:2015 PL d, "
        "Category 3; scan angle 190 deg. Protection zone for 70/150 mm objects: "
        "8.4 m (standard mode), 5.7 m (high-speed mode); for 30 mm objects 2.9 m / "
        "2.0 m. Response time (ON to OFF): 160-1280 ms standard mode, 80-640 ms "
        "high-speed mode (2 to 16 scans); network variants add 6 ms (PROFIsafe) or "
        "10 ms (CIP Safety). The registry stores the high-speed-mode values for "
        "70/150 mm objects (5.7 m, 80 ms), the mode a moving base would use."
    ),
)

UNITREE_M107_MOTOR = _ds(
    "prov:unitree-m107-motor",
    "Unitree M107 High Torque Joint Motor Technical Specifications",
    "https://www.unitree.com",
    verified="2026-09-18",
    notes="Planetary/QDD joint motor providing 360 N*m peak torque used in humanoid hip and knee joints; 1.9 kg. Rated torque, gear ratio, inertia, resistance, and current are MLSysIM estimates. The link is the maker's home page; we have no data sheet for this motor.",
)

TMOTOR_AK80_9 = _ds(
    "prov:tmotor-ak80-9",
    "T-Motor AK80-9 Dynamic Actuator Specifications",
    "https://www.cubemars.com/goods.php?id=982",
    verified="2026-12-24",
    notes="Product page: 9 N m rated, 18 N m peak, 22.3 A peak, 170 mOhm phase to phase, 485 g. 9:1 planetary quasi-direct-drive actuator for dynamic legged robotics.",
)

DYNAMIXEL_XM430 = _ds(
    "prov:dynamixel-xm430-w350",
    "ROBOTIS DYNAMIXEL XM430-W350-T/R E-Manual",
    "https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/",
    verified="2026-09-18",
    notes="Integrated robot actuator with contactless absolute encoder, TTL/RS-485 multidrop bus.",
)




ESP32_S3 = _ds(
    "prov:esp32-s3-datasheet",
    "Espressif ESP32-S3 technical reference manual",
    "https://www.espressif.com/en/products/socs/esp32-s3",
)



# --- Models ---


META_LLAMA = _ds(
    "prov:meta-llama-model-card",
    "Meta Llama model card / Hugging Face model documentation",
    "https://github.com/meta-llama/llama-models",
)






NVIDIA_DLE_RESNET50_A100_TRAINING = Provenance(
    id="prov:nvidia-dle-resnet50-a100-training",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="NVIDIA DeepLearningExamples, ResNet-50 v1.5 training performance on DGX A100 (8x A100 80GB), mixed precision",
    url="https://github.com/NVIDIA/DeepLearningExamples/tree/master/MxNet/Classification/RN50v1.5",
    verified="2026-10-13",
    notes=(
        "Measured per-GPU training throughput: MXNet (mxnet-22.10 container) 3,411 img/s on 1 GPU and "
        "26,674 img/s on 8 (3,334 per GPU); PyTorch 2,470 and 16,621 (2,078 per GPU); TensorFlow (A100 "
        "40GB) 2,375 and 17,400 (2,175 per GPU). 3,200 img/s is the well-tuned anchor, just below the "
        "fastest framework's 8-GPU rate. Replaces an unverified 'MLPerf Training v3.0' attribution."
    ),
)

MLPERF_TRAINING_RESNET50_QUALITY_TARGET = Provenance(
    id="prov:mlperf-training-resnet50-quality-target",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref=(
        "MLCommons, MLPerf Training Rules, benchmark table: Vision / Image classification / "
        "ResNet-50 v1.5, quality target 75.90% classification (top-1 on ImageNet validation)"
    ),
    url="https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc",
    verified="2026-11-20",
    notes="The accuracy a training submission must reach before its time is counted.",
)

MLPERF_TRAINING_V31_RESNET50_H100 = Provenance(
    id="prov:mlperf-training-v31-resnet50-h100",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref=(
        "MLPerf Training v3.1 (November 2023), closed division, available on-premises: "
        "NVIDIA Eos_n8 (8x DGX H100, 64 H100-SXM5-80GB, MXNet NVIDIA Release 23.09), "
        "ResNet-50; five runs, each 35 epochs in 2.49 min"
    ),
    url="https://github.com/mlcommons/training_results_v3.1/tree/main/NVIDIA/results/eos_n8_ngc23.09_mxnet/resnet",
    verified="2026-10-19",
    notes=(
        "Per-accelerator rate = median logged training throughput (tracked_stats, "
        "about 318,100 img/s across the five result logs) / 64 = about 4,970 img/s, "
        "rounded to 5,000. End-to-end including evaluation is about 4,680 img/s. "
        "The single-node Eos_n1 submission (8 H100, same release) logs about 7,050 "
        "img/s per accelerator, so the per-accelerator rate falls with scale."
    ),
)


MLPERF_INFERENCE_V50_RESNET50_H100 = Provenance(
    id="prov:mlperf-inference-v50-resnet50-h100",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="MLPerf Inference v5.0 Datacenter, closed division, ResNet-50: Cisco UCS C885A M8 (8x H100-SXM-80GB, TensorRT, INT8), result 5.0-0010; Offline 715,761 samples/s, Server 652,002 samples/s at p99 10.86 ms under a 15 ms bound",
    url="https://github.com/mlcommons/inference_results_v5.0/tree/main/closed/Cisco/results/C885A_H100_SXMx8_TRT/resnet50",
    verified="2026-10-12",
    notes="Per-accelerator figures divide the eight-GPU system result by eight, as MLCommons and NVIDIA do; MLPerf itself reports system throughput.",
)

NVIDIA_NIM_LLAMA3_8B_H100 = Provenance(
    id="prov:nvidia-nim-llama3-8b-h100",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="NVIDIA NIM LLM benchmarking results for Llama 3.x 8B on H100",
    url="https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html",
    verified="2026-05-31",
    notes="Used as a broad H100 Llama-family ITL sanity range; exact serving latency depends on engine, prompt shape, batching, and precision.",
)

BROWN_GPT3_2020 = _lit(
    "prov:gpt3-brown-2020",
    "Brown et al. (2020), Language Models are Few-Shot Learners",
    url="https://arxiv.org/abs/2005.14165",
)

IMAGENET_DATASET = _lit(
    "prov:imagenet-ilsvrc-2015",
    "Russakovsky et al. (2015), ImageNet Large Scale Visual Recognition Challenge",
    url="https://arxiv.org/abs/1409.0575",
)

MSWC_DATASET = _lit(
    "prov:mswc-2021",
    "Mazumder et al. (2021), Multilingual Spoken Words Corpus",
    url="https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract-round2.html",
)

CIFAR10_DATASET = _lit(
    "prov:cifar10-2009",
    "Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images",
    url="https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf",
)

MNIST_DATASET = _lit(
    "prov:mnist-1998",
    "LeCun et al. (1998), Gradient-Based Learning Applied to Document Recognition",
    url="http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf",
)

OPEN_X_EMBODIMENT_DATASET = _lit(
    "prov:open-x-embodiment-2023",
    "Open X-Embodiment Collaboration et al. (2023), Open X-Embodiment: Robotic Learning Datasets and RT-X Models",
    url="https://arxiv.org/abs/2310.08864",
    verified="2026-09-18",
    notes="The paper reports 1M+ real robot trajectories across 22 embodiments, 527 skills, and 160,266 tasks, pooled from 60 existing robot datasets; episodes stores that rounded lower bound. The release overview sheet (v1.0) lists 1,372,481 physical episodes. For the exact composition, see the Tier 2 CSV.",
)

DROID_DATASET = _lit(
    "prov:droid-dataset-2024",
    "Khazatsky et al. (2024), DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset",
    url="https://arxiv.org/abs/2403.12945",
    verified="2026-09-18",
    notes="76k demonstration trajectories, 350 hours of Franka interaction data across diverse household and industrial environments.",
)

BRIDGE_DATA_V2_DATASET = _lit(
    "prov:bridge-data-v2-2023",
    "Walke et al. (2023), BridgeData V2: A Dataset for Robot Learning at Scale, CoRL 2023",
    url="https://arxiv.org/abs/2308.12952",
    verified="2026-12-17",
    notes="60,096 trajectories across 24 environments with a WidowX 250 (Abstract and Sec. 3); 5 Hz control frequency.",
)

ALOHA_BIMANUAL_DATASET = _lit(
    "prov:aloha-bimanual-dataset-2023",
    "Zhao et al. (2023), Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
    url="https://arxiv.org/abs/2304.13705",
    verified="2026-12-24",
    notes=(
        "Sec. V.B: for the six real-world tasks, 'We record 50 demonstrations for each task, except for "
        "Thread Velcro which has 100', recorded at 50 Hz; each of the two simulated tasks has 50 scripted and "
        "50 human demonstrations. The registry count of 100 is the Thread Velcro task alone, the largest "
        "single-task set, not the whole collection (350 real-task demonstrations)."
    ),
)

DEPLOYMENT_ENVELOPES = _est(
    "prov:mlsysim-deployment-envelopes",
    "MLSysIM deployment envelope defaults for cloud, edge, mobile, and TinyML systems",
    notes="Pedagogical order-of-magnitude envelopes used for first-pass deployment reasoning; not vendor SLA targets.",
)

SWE_BENCH_HARNESS = Provenance(
    id="prov:swe-bench-harness",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref=(
        "Illustrative SWE-bench-style coding agent profile; benchmark from "
        "Jimenez et al. (2024), SWE-bench: Can Language Models Resolve "
        "Real-World GitHub Issues? (ICLR 2024)"
    ),
    url="https://arxiv.org/abs/2310.06770",
    verified="2026-09-15",
    notes=(
        "The paper defines the benchmark only. Its full text does not contain "
        "the 128,000-token context_window, 32,000-token working_memory, 5 ms "
        "sandbox_startup_latency, Llama 3 70B reference model, or DGX H100 "
        "serving node; it evaluates models such as gpt-4-32k and Claude 2 at "
        "their own context limits. These values are MLSysIM teaching "
        "assumptions."
    ),
)


TEST_TIME_DELIBERATION = Provenance(
    id="prov:test-time-deliberation",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref=(
        "Illustrative tree-search deliberation agent profile; test-time compute "
        "scaling from Snell et al. (2024), Scaling LLM Test-Time Compute "
        "Optimally can be More Effective than Scaling Model Parameters"
    ),
    url="https://arxiv.org/abs/2408.03314",
    verified="2026-09-15",
    notes=(
        "The paper studies best-of-N, beam search, and lookahead search guided "
        "by a process reward model, using PaLM 2-S* on the MATH benchmark. Its "
        "full text does not contain the 64,000-token context_window, "
        "16,000-token working_memory, 8 deliberation_branches, 0.15 "
        "verifier_cost_ratio, or an MCTS agent. These values are MLSysIM "
        "teaching assumptions."
    ),
)

MULTI_AGENT_ORCHESTRATION = Provenance(
    id="prov:multi-agent-orchestration",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref=(
        "Illustrative supervisor-worker multi-agent fleet profile; orchestration "
        "frameworks from Hong et al. (2023), MetaGPT, and Wu et al. (2023), "
        "AutoGen (arXiv:2308.08155)"
    ),
    url="https://arxiv.org/abs/2308.00352",
    verified="2026-09-15",
    notes=(
        "Neither paper's full text contains the 0.03 "
        "coordination_overhead_beta, the 32,000-token context_window, or the "
        "8,000-token working_memory, and neither defines a linear coordination "
        "coefficient. These values are MLSysIM teaching assumptions."
    ),
)

STREAMING_VOICE_AGENT_PROFILE = Provenance(
    id="prov:streaming-voice-agent-profile",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative real-time streaming voice agent profile",
    verified="2026-09-15",
    notes=(
        "The 8,000-token context_window, 2,000-token working_memory, and 0 ms "
        "sandbox_startup_latency are MLSysIM teaching assumptions with no "
        "published source."
    ),
)

RESEARCH_AGENT_WORKLOAD = Provenance(
    id="prov:research-agent-workload",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref=(
        "Illustrative orchestrator-worker research agent workload; token "
        "multiples from Hadfield et al. (2025), How We Built Our Multi-Agent "
        "Research System, Anthropic Engineering Blog"
    ),
    url="https://www.anthropic.com/engineering/built-multi-agent-research-system",
    verified="2026-09-29",
    notes=(
        "Sourced: agent_token_multiple = 4 and fanout_token_multiple = 15 "
        "quote the report's 'agents typically use about 4x more tokens than "
        "chat interactions, and multi-agent systems use about 15x more tokens "
        "than chats', measured on the builders' own data. Teaching "
        "assumptions with no published source: the 20-turn horizon, 100 "
        "untrusted documents read per task, the 16,000-input and 800-output "
        "token chat answer, the USD 0.10 search/fetch and USD 0.05 rubric "
        "charges per attempt, the 0.60 acceptance probability, and the USL "
        "coefficients sigma = 0.10 and kappa = 0.002."
    ),
)

REMEDIATION_AGENT_WORKLOAD = Provenance(
    id="prov:remediation-agent-workload",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative on-call remediation agent workload (approved production configuration change)",
    verified="2026-09-29",
    notes=(
        "Every value is an MLSysIM teaching assumption with no published "
        "source: 10-turn horizon, 10 untrusted items (alerts, log excerpts) "
        "per task, USD 0.15 model, USD 0.10 tool, and USD 0.20 health-check "
        "charges per attempt, 0.70 acceptance probability, 2 approval requests "
        "per hour, 6 min diagnosis, 15 min mean approval decision, 9 min "
        "apply-and-verify, 10 min reviewer effort at USD 120 per hour, 0.04 "
        "probability a proposed fleet change is wrong, USD 12,000 impact of a "
        "committed wrong change, 0.80 canary catch rate, and 0.90 of a caught "
        "change's impact recovered by canary revert."
    ),
)

SUPPORT_AGENT_WORKLOAD = Provenance(
    id="prov:support-agent-workload",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative customer-support agent workload (short interactive sessions)",
    verified="2026-09-29",
    notes=(
        "Every value is an MLSysIM teaching assumption with no published "
        "source: 6-turn session, 6 untrusted items (messages, attachments) per "
        "session, 8,192-token session context with a 6,144-token shared "
        "prefix, 150-token replies, 2 s generation residence and 20 s customer "
        "reply time per turn, USD 0.03 model, USD 0.01 record-lookup, and "
        "USD 0.01 grounding-check charges per session, 0.85 acceptance "
        "probability, and a USD 4 human handoff per rejected session."
    ),
)

MLOPS_DRIFT_THRESHOLDS = _conv(
    "prov:mlops-drift-threshold-conventions",
    "Common PSI and two-sample Kolmogorov-Smirnov drift-threshold conventions",
    notes="PSI bands and KS coefficient are common monitoring defaults; production thresholds should be calibrated per application.",
)

MEMORY_SOFT_ERROR_RATE = _est(
    "prov:memory-soft-error-rate-estimate",
    "Order-of-magnitude memory soft-error bit rate for reliability and monitoring examples",
    notes="Used as a teaching-scale sanity anchor rather than a device-specific FIT rate.",
)

HBM_SOFT_ERROR_FIT_PER_MBIT = _est(
    "prov:hbm-soft-error-fit-per-mbit",
    "Unprotected HBM soft-error rate, low end of the published 200-5000 FIT/Mbit DRAM range",
    notes=(
        "Teaching-scale figure (250 FIT/Mbit) at the low end of the 200-5000 FIT/Mbit "
        "DRAM soft-error range reported in the soft-error literature (Tezzaron, 'Soft "
        "Errors in Electronic Memory'; en.wikipedia.org/wiki/Soft_error). Motivates why "
        "unprotected HBM at fleet scale mandates ECC; not a device-specific datasheet value."
    ),
    url="https://tezzaron.com/media/soft_errors_1_1_secure.pdf",
)





ORCHESTRATION_ASSUMPTIONS = _est(
    "prov:mlsysim-orchestration-assumptions",
    "MLSysIM cluster orchestration defaults for utilization, queue discipline, and job duration",
    notes="First-pass scheduler assumptions for analytical examples; production clusters should calibrate from trace data.",
)

FLEET_EVOLUTION_HEURISTIC = Provenance(
    id="prov:fleet-evolution-heuristic",
    kind=ProvenanceKind.HEURISTIC,
    ref="MLSysIM fleet-evolution heuristic for conclusion synthesis",
    notes=(
        "Pedagogical multiplicative gain profile used to reason about how "
        "hardware, algorithmic, and orchestration improvements combine. The "
        "numbers are scenario anchors, not forecasts."
    ),
    verified="2026-06-06",
)

CRITICAL_BATCH_SIZE_ESTIMATES = _est(
    "prov:mccandlish-critical-batch-2018",
    "McCandlish et al. (2018), An Empirical Model of Large-Batch Training",
    url="https://arxiv.org/abs/1812.06162",
    notes="Order-of-magnitude critical batch size anchors; the BERT, GPT-3, and default entries are MLSysIM estimates for analytical examples, not values from the paper.",
)






CHINCHILLA = _lit(
    "prov:hoffmann-chinchilla-2022",
    "Hoffmann et al. (2022), Training Compute-Optimal Large Language Models",
    url="https://arxiv.org/abs/2203.15556",
)

# Gopher specifications.
RAE_GOPHER_2021 = _lit(
    "prov:rae-gopher-2021",
    "Rae et al. (2021), Scaling Language Models: Methods, Analysis & Insights from Training Gopher (Table 1: 280B parameters, 80 layers, 128 heads, key/value size 128, d_model 16,384; 300B training tokens)",
    url="https://arxiv.org/abs/2112.11446",
    verified="2026-12-20",
)
# Transistor counts double every two years and training compute every 3.4 months.
MOORE_1975 = _lit(
    "prov:moore-1975",
    "Moore (1975), Progress in Digital Integrated Electronics, IEDM Technical Digest: revised the component-count doubling from yearly to about every two years",
    url="https://ieeexplore.ieee.org/document/1478174",
    verified="2026-12-20",
)
EPOCH_NOTABLE_COMPUTE_TREND_2024 = _lit(
    "prov:epoch-notable-compute-trend-2024",
    "Rahman and Owen (2024), The training compute of notable AI models has been doubling roughly every six months, Epoch AI",
    url="https://epoch.ai/data-insights/compute-trend-post-2010",
    verified="2026-12-27",
)
AMODEI_HERNANDEZ_2018 = _lit(
    "prov:amodei-hernandez-2018",
    "Amodei and Hernandez (2018), AI and Compute, OpenAI: training compute of the largest runs since 2012 doubled every 3.4 months",
    url="https://openai.com/index/ai-and-compute/",
    verified="2026-12-20",
)

PALM_MFU = _lit(
    "prov:chowdhery-palm-2022",
    "Chowdhery et al. (2022), PaLM: Scaling Language Modeling with Pathways",
    url="https://arxiv.org/abs/2204.02311",
)

POPE_INFERENCE = _lit(
    "prov:pope-inference-2023",
    "Pope et al. (2023), Efficiently Scaling Transformer Inference",
    url="https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html",
)




GPT2_TRAINING_COST_EST = _est(
    "prov:gpt2-training-cost-estimate",
    "Community estimate of GPT-2 (1.5B) cloud training cost in 2019 (~$50K)",
    notes="Order-of-magnitude anchor for the training-vs-inference cost asymmetry; OpenAI did not disclose a figure.",
)

GPT4_TRAINING_COST_EST = _est(
    "prov:gpt4-training-cost-estimate",
    "Industry-reported nine-figure estimate for GPT-4-class training (Altman: 'more than $100 million', Wired, 2023)",
    url="https://www.wired.com/story/openai-ceo-sam-altman-the-age-of-giant-ai-models-is-already-over/",
    notes="Pedagogical anchor; OpenAI has not disclosed the exact training cost.",
)

MEGATRON_OVERLAP = _lit(
    "prov:shoeybi-megatron-2019",
    "Shoeybi et al. (2019), Megatron-LM: Training Multi-Billion Parameter Language Models",
    url="https://arxiv.org/abs/1909.08053",
)

OVERLAP_EFFICIENCY_ASSUMPTION = _conv(
    "prov:overlap-efficiency-assumption",
    "MLSysIM assumes 85% of communication time overlaps compute. No published source supports this default.",
    notes=(
        "Pati et al., Tale of Two Cs, Fig. 14 discussion, p. 9, model a future Transformer. "
        "Communication occupies 47% of runtime without overlap and 9% with overlap. "
        "The hidden share of communication time is 16.07% for that schedule. "
        "https://pages.cs.wisc.edu/~sinclair/papers/spati-iiswc23-totc.pdf#page=9"
    ),
)

COMPUTE_EFFICIENCY_DEFAULT = _conv(
    "prov:compute-efficiency-default",
    "MLSysIM assumes 50% compute efficiency. No published source supports this universal default.",
    notes=(
        "Chowdhery et al. (2022), PaLM, Table 3, p. 9, report 46.2% model FLOPs utilization "
        "and 57.8% hardware FLOPs utilization for PaLM 540B. https://arxiv.org/pdf/2204.02311"
    ),
)

SCALING_EFFICIENCY_RULE_OF_THUMB = _conv(
    "prov:scaling-efficiency-rule-of-thumb",
    "Common industry rule-of-thumb (~90% parallel efficiency on well-tuned clusters)",
)


DGX_H100_SYSTEM_SPEC = _ds(
    "prov:nvidia-dgx-h100-system-spec",
    "NVIDIA DGX H100 System Datasheet and Architecture Whitepaper",
    url="https://resources.nvidia.com/en-us-dgx-systems/dgx-h100-datasheet",
    notes=(
        "Official NVIDIA DGX H100 chassis specification: 8x H100 80GB SXM5 GPUs, "
        "Dual Intel Xeon Platinum 8480C processors (112 cores / 224 threads total), "
        "2 TB DDR5-4800 RAM across 16 channels, 8x ConnectX-7 400 Gbps InfiniBand OSFP ports, "
        "30.72 TB internal NVMe U.2 storage in RAID-0."
    ),
)

HGX_H100_EPYC_SYSTEM_SPEC = _ds(
    "prov:supermicro-hgx-h100-epyc-spec",
    "Supermicro AS-8125GS-TNHR / Dell PowerEdge XE9680 HGX H100 8-GPU Datasheet",
    url="https://www.supermicro.com/en/products/system/gpu/8u/as-8125gs-tnhr",
    notes=(
        "High-density agent evaluation node: 8x H100 80GB SXM5 GPUs, Dual AMD EPYC 9654 "
        "processors (192 physical Zen 4 cores / 384 threads total), 1.5 TB DDR5-4800 RAM "
        "across 24 memory channels (921.6 GB/s peak, both sockets), PCIe Gen5 NVMe arrays."
    ),
)

APPLE_M3_MAX_WORKSTATION_SPEC = _ds(
    "prov:apple-m3-max-workstation-spec",
    "Apple MacBook Pro 16-inch M3 Max Technical Specifications",
    url="https://www.apple.com/macbook-pro/specs/",
    notes=(
        "Apple Silicon unified memory developer baseline: 16-core CPU (12 Performance + 4 Efficiency), "
        "40-core GPU, 128 GiB unified LPDDR5X at 400 GB/s shared between CPU and GPU."
    ),
)

GIBIANSKY_ALLREDUCE = _lit(
    "prov:gibiansky-allreduce-factor",
    "Gibiansky (2017), Ring AllReduce communication identity (2× factor)",
    url="https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/",
)

INFINIBAND_SPEC = _ds(
    "prov:infiniband-trade-association-spec",
    "InfiniBand Trade Association link-speed specifications",
    "https://www.infinibandta.org/",
)

INFINIBAND_NDR_GBS = Provenance(
    id="prov:infiniband-ndr-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="InfiniBand NDR 400 Gbps per port → 50 GB/s",
    url="https://www.infinibandta.org/",
    notes="Byte rate = line rate ÷ 8.",
    verified="2026-03-06",
)

INFINIBAND_HDR_GBS = Provenance(
    id="prov:infiniband-hdr-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="InfiniBand HDR 200 Gbps per port → 25 GB/s",
    url="https://www.infinibandta.org/",
    notes="Byte rate = line rate ÷ 8.",
    verified="2026-03-06",
)

INFINIBAND_XDR_GBS = Provenance(
    id="prov:infiniband-xdr-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="InfiniBand XDR 800 Gbps per port → 100 GB/s",
    url="https://www.infinibandta.org/",
    notes="Byte rate = line rate ÷ 8 (2025 generation).",
    verified="2026-03-06",
)

INFINIBAND_GDR_GBS = Provenance(
    id="prov:infiniband-gdr-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="InfiniBand GDR 1.6 Tb/s per port (IBTA roadmap, after XDR 800 Gb/s) → 200 GB/s",
    url="https://www.infinibandta.org/infiniband-roadmap/",
    notes="Byte rate = line rate ÷ 8. Roadmap generation, not shipping.",
    verified="2026-12-17",
)

ETHERNET_400G_GBS = Provenance(
    id="prov:ethernet-400g-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="400 GbE → 50 GB/s",
    notes="Byte rate = 400 Gb/s ÷ 8.",
    verified="2026-03-06",
)

ETHERNET_1P6T_GBS = Provenance(
    id="prov:ethernet-1p6t-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="IEEE Std 802.3dj-2026, 1.6 Tb/s Ethernet (8 x 200 Gb/s lanes) → 200 GB/s",
    url="https://standards.ieee.org/ieee/802.3dj/11067/",
    notes="Byte rate = 1600 Gb/s ÷ 8.",
    verified="2026-12-17",
)

ETHERNET_800G_GBS = Provenance(
    id="prov:ethernet-800g-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="800 GbE → 100 GB/s",
    notes="Byte rate = 800 Gb/s ÷ 8.",
    verified="2026-03-06",
)

ROCE_100G_GBS = Provenance(
    id="prov:roce-100g-gbs-derived",
    kind=ProvenanceKind.DERIVED,
    ref="100 GbE RoCE → 12.5 GB/s",
    notes="Byte rate = 100 Gb/s ÷ 8.",
    verified="2026-03-06",
)

FABRIC_LATENCY_ASSUMPTIONS = _conv(
    "prov:fabric-latency-assumptions",
    "MLSysIM α-model one-way latency anchors (InfiniBand NDR/HDR, RoCE, TCP)",
    notes="Order-of-magnitude μs values for napkin math; not vendor QoS guarantees.",
)

EFFECTIVE_COLLECTIVE_ALPHA_RANGES = _est(
    "prov:effective-collective-alpha-ranges",
    "Effective per-message collective-launch latency (alpha) ranges by interconnect: NVLink 4.0, "
    "PCIe Gen5, InfiniBand NDR and HDR, 100G RoCE",
    notes=(
        "Teaching assumption, not a vendor figure: alpha here is the effective SINGLE-HOP "
        "adjacent-rank collective-launch latency (RDMA NIC + single switch hop + communication "
        "library software stack), so it sits above single-hop board/link wire latencies in "
        "Tech.Interconnect (NVLink 0.5 us, PCIe Gen5 1 us), whereas Fabrics.*.latency (IB NDR "
        "5 us, IB HDR 7 us, RoCE 10 us) models multi-hop end-to-end cluster fabric transit across "
        "leaf-spine-leaf switches, optics, and FEC. Ranges: NVLink 1-2 us, PCIe Gen5 2-5 us, IB NDR "
        "1-3 us, IB HDR 2-5 us, RoCE 100G 5-10 us. They bracket the single-value anchors AlphaNdr "
        "(1.5 us) and AlphaRoce (5 us) from prov:fabric-latency-assumptions."
    ),
    verified="2026-10-15",
)

SWITCH_OPTICS_REFERENCE = _conv(
    "prov:switch-optics-reference",
    "Datacenter switch-ASIC capacity (51.2T/102.4T) and 400G optics power (pluggable/CPO) reference figures",
    notes=(
        "The 10 W per 400G pluggable module (about 25 pJ/bit) is an MLSysIM sizing assumption with no published source; "
        "a link has two modules. "
        "The 10 W per 400G co-packaged optics port is an MLSysIM sizing assumption with no published source. "
        "CPO Assembly Guidance Document v1.0, Section 3, Table 2, p. 8, budgets 8 W per 400G "
        "for the optical module in a 51T assembly (Poptic). The switch IC has a separate budget. "
        "https://www.optcore.net/wp-content/uploads/CPO-Assembly-Guidance-Doc-V1.0-FINAL.pdf#page=8"
    ),
)

NVIDIA_QUANTUM2_QM97XX_SWITCH = _ds(
    "prov:nvidia-quantum2-qm97xx-switch",
    "NVIDIA QM97XX 1U NDR 400Gbps InfiniBand Switch Systems User Manual",
    "https://networking-docs.nvidia.com/qm97x0hw/introduction",
    verified="2026-06-01",
    notes="QM9700/QM9701/QM9790-class switches: 64 NDR 400 Gb/s ports and 51.2 Tb/s aggregate bidirectional throughput.",
)

NDR_LEAF_SPINE_64_PORT_SPLIT = _conv(
    "prov:ndr-leaf-spine-64-port-split",
    "Reference non-oversubscribed two-tier leaf-spine split for a 64-port NDR switch",
    notes="Uses 32 endpoint downlinks and 32 spine uplinks per leaf switch.",
)

NETWORK_ENERGY_ANCHORS = _conv(
    "prov:network-energy-anchors",
    "Network data-transfer energy anchors (5G per-MB, generic per-KB)",
    notes="Order-of-magnitude transfer-energy figures for intuition; not measured device values.",
)

RECOVERY_TIME_ASSUMPTIONS = _conv(
    "prov:recovery-time-assumptions",
    "Fleet recovery design assumptions (heartbeat, reschedule, checkpoint BW)",
    notes="Engineering targets for reliability analyses; calibrate from cluster traces when available.",
)

OVERHEAD_BUDGETS = _conv(
    "prov:overhead-budgets",
    "Combined overhead budgets (pipeline, checkpoint, failure, maintenance)",
    notes="Fractions of wall time for 10k+ GPU training scenarios.",
)

SCALING_EFFICIENCY_TIERS = _conv(
    "prov:scaling-efficiency-tiers",
    "MLSysIM assumption: small-job scaling efficiency (32 GPUs)",
    notes="Only the 32-GPU tier; larger tiers are modeled (prov:scaling-efficiency-reference-job-modeled).",
)

ENERGY_HIERARCHY_CONVENTIONS = _conv(
    "prov:energy-hierarchy-conventions",
    "Simplified energy hierarchy: architecture-class effective pJ/FLOP (CPU→ASIC) and per-byte data-movement cost (register→network)",
    notes="Order-of-magnitude teaching figures; effective system-level energy, consistent with the Horowitz (2014) energy trend.",
)

AMBA_AXI4_SPEC = _ds(
    "prov:amba-axi4-spec",
    "Arm AMBA AXI and ACE Protocol Specification (IHI 0022): AXI4 INCR bursts of "
    "1 to 256 transfers (AxLEN + 1); a burst must not cross a 4 KB address boundary",
    "https://developer.arm.com/documentation/ihi0022/latest",
    verified="2026-12-20",
    notes=(
        "Confirmed 2026-12-20 against secondary sources quoting the specification "
        "(Arm Community forum thread 8138; ZipCPU, AXI address limits, 2020); the Arm "
        "document itself was not read directly."
    ),
)

LPDDR5_6400_TIMINGS = _ds(
    "prov:lpddr5-6400-timings",
    "JEDEC JESD209-5C LPDDR5-6400 timings as encoded in the Ramulator 2.0 "
    "LPDDR5_6400 preset (tCK = 1250 ps; nRCD = 15, nRP = 15, nRPab = 17 cycles)",
    "https://github.com/CMU-SAFARI/ramulator2/blob/main/python/ramulator/dram/lpddr5.py",
    verified="2026-09-29",
    notes=(
        "Bank organization: bank-group mode has 4 bank groups of 4 "
        "banks, the 8-bank mode 8 banks (Synopsys, Key Features Designers Should Know "
        "About LPDDR5; Steiner et al. 2022, MEMSYS, doi 10.1145/3565053.3565062). "
        "Checked at ramulator2 main 72427a1bba (2026-09-02). BG mode, CKR 4:1: "
        "t_RCD = t_RP(per bank) = 15 x 1.25 ns = 18.75 ns. The JEDEC standard is "
        "not read directly (jedec.org access), so the values rest on the "
        "simulator's encoding of JESD209-5C Table 339/340. The analog minima "
        "t_RCD,min = t_RPpb,min = 18 ns and t_RPab,min = 21 ns, and the x16 "
        "(16-bit) channel width, agree with a second independent encoding: "
        "coreboot util/spd_tools/src/spd_gen/lp5.go (TRCDMinNs = 18, "
        "TRPPBMinNs = 18, TRPABMinNs = 21, 'Table 372 from JESD209-5B'; channel "
        "widths 8 or 16 bits), read 2026-09-29."
    ),
)

JEDEC_MEMORY_INTERFACE_WIDTHS = _conv(
    "prov:jedec-memory-interface-widths",
    "JEDEC JESD238 (HBM3) and JESD79-5 (DDR5) interface widths",
    notes=(
        "HBM3: 1,024 data bits per stack in 16 channels of 64 bits. "
        "DDR5: 64 data bits per DIMM channel as two independent 32-bit subchannels. "
        "The DDR5-4800 speed grade transfers 4,800 MT/s per pin."
    ),
)

HBM_GENERATION_INTERFACES = _conv(
    "prov:hbm-generation-interfaces",
    "HBM interface widths (JEDEC JESD235, JESD238, JESD270-4) and representative per-pin data rates",
    notes=(
        "HBM1: 1,024 bits at 1 Gb/s, 128 GB/s per stack. HBM3E: 1,024 bits; "
        "the 9.2 Gb/s rate is the entry speed of shipping parts, not a JEDEC limit (Siemens "
        "HBM3E/HBM4 design guide, 2026: 9.2 to 9.8 Gb/s typical), about 1.2 TB/s per stack. "
        "HBM4 (JESD270-4, April 2025): 2,048 bits at up to 8 Gb/s, 2 TB/s per stack."
    ),
)

MEMORY_INTERFACE_BANDWIDTH_TIERS = _conv(
    "prov:memory-interface-bandwidth-tiers",
    "Representative memory-interface bandwidth tiers",
    notes=(
        "Technology-class bandwidth anchors for DDR4-3200, HBM2, HBM3, and "
        "GDDR6X used in memory-protection and hierarchy examples. DDR4-3200 is one "
        "64-bit DIMM channel: 3,200 MT/s x 8 B = 25.6 GB/s (JEDEC module name PC4-25600); "
        "a dual-channel host has 51.2 GB/s."
    ),
)

MEMORY_PROTECTION_OVERHEADS = _conv(
    "prov:memory-protection-overheads",
    "Memory protection overhead conventions",
    notes=(
        "SECDED-style ECC reserve is represented as 12.5 percent parity overhead; "
        "no-ECC profile is included for comparative GDDR-style examples."
    ),
)

WUE_ANCHORS = _conv(
    "prov:wue-anchors",
    "Water-usage effectiveness (WUE) tiers for sustainability examples",
)

RACK_POWER_TIERS = _conv(
    "prov:rack-power-tiers",
    "Rack power tiers (traditional vs AI cluster, air-cooling limit)",
)

DGX_H100_RACK_REFERENCE = _conv(
    "prov:dgx-h100-rack-reference",
    "Reference DGX H100 rack profile",
    notes=(
        "Four DGX H100 nodes per rack (32 H100 GPUs, 22.4 kW at 700 W TDP) matching the DGX H100 "
        "User Guide maximum of 10.2 kW IT per node (40.8 kW IT per rack: 22.4 kW GPUs + 9.6 kW "
        "host CPUs/DRAM/NVMe/fans + 3.2 kW NVSwitch at 800 W/node + 1.6 kW InfiniBand NICs/optics "
        "+ 4.0 kW PSU/VRD conversion) plus 6.2 kW facility cooling allocation (47.0 kW total, "
        "implied PUE 1.152 >= 1.12 best air-cooled), consistent with the NVIDIA DGX SuperPOD H100 "
        "reference architecture ('power consumption per rack exceeds 40 kW'). The internal "
        "non-GPU IT component split is an engineering decomposition pinned to the 40.8 kW IT total "
        "(updated 2026-12-25)."
    ),
)

STORAGE_TRAINING_CORPUS_REFERENCE = _conv(
    "prov:storage-training-corpus-reference",
    "Reference 175B-model storage running example",
    notes=(
        "Storage scenario: 1.5T training tokens, 3 TB compressed "
        "source corpus, 4-byte token IDs, and 14 bytes/parameter resumable mixed-precision "
        "Adam checkpoint storage (FP16 weights, FP32 master weights, and two FP32 moments)."
    ),
)

MODEL_LOADING_SCENARIO_ASSUMPTIONS = _est(
    "prov:model-loading-scenario-assumptions",
    "Reference model-loading scenario assumptions",
    notes=(
        "Representative cold-start loading anchors for serialized model checkpoints; "
        "values are teaching-scale assumptions and should be calibrated from fleet "
        "measurements for production sizing."
    ),
)

REPLICA_COLD_START_SCENARIO = _est(
    "prov:replica-cold-start-scenario",
    "Reference cold start of a newly placed LLM serving replica",
    notes=(
        "Documented teaching assumption: 60 seconds to acquire and boot an instance, the weight "
        "artifact fetched from object storage at an effective 0.5 GB/s, and 60 seconds of device "
        "loading and warmup. Calibrate all three from fleet measurements for production sizing; "
        "cached artifacts or overlapped phases shorten the path, shared storage lengthens it."
    ),
    verified="2026-10-15",
)

LLM_SERVING_PRECISION_DIVIDEND_PROFILE = _est(
    "prov:llm-serving-precision-dividend-profile",
    "Reference LLM serving precision-dividend profile",
    notes=(
        "Reusable deployment-shape assumptions for the performance-engineering "
        "70B LLM KV-cache and batch-size example."
    ),
)

HETEROGENEOUS_ROUTING_SCENARIO = _est(
    "prov:heterogeneous-routing-scenario",
    "Reference heterogeneous GPU routing scenario",
    notes=(
        "Reusable H100/A100 server counts, per-server service rates, and traffic "
        "target for the inference weighted-routing example."
    ),
)

CIRCUIT_BREAKER_SERVING_PROFILE = _est(
    "prov:circuit-breaker-serving-profile",
    "Reference GPU inference circuit-breaker profile",
    notes=(
        "Reusable threshold and recovery-window assumptions for teaching "
        "GPU inference circuit-breaker behavior; production thresholds should "
        "be calibrated from service SLOs and fleet telemetry."
    ),
)

CHECKPOINT_ARCHETYPE_SCENARIO_ASSUMPTIONS = _est(
    "prov:checkpoint-archetype-scenario-assumptions",
    "Reference checkpoint-size archetype assumptions",
    notes=(
        "Representative checkpoint footprints and bytes-per-parameter policy used "
        "to compare fault-tolerance overhead across model families."
    ),
)

CLOUD_PRICING_2024 = Provenance(
    id="prov:cloud-pricing-2024",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative US cloud list prices (2024–2025 order of magnitude)",
    notes="GPU-hour, egress, and electricity rate anchors; not a specific vendor quote.",
    verified="2026-03-06",
)

STORAGE_PRICING_2024 = Provenance(
    id="prov:storage-pricing-2024",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative cloud/object-storage list prices (2024 order of magnitude)",
    notes="S3, Glacier, and NVMe tier rate anchors for data-engineering scenarios.",
    verified="2026-03-06",
)

LABELING_PRICING_2024 = Provenance(
    id="prov:labeling-pricing-2024",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative data-labeling cost ranges (2024 estimates)",
    notes="Crowd, bounding-box, and medical labeling tiers for workflow examples.",
    verified="2026-03-06",
)

FLEET_ECONOMICS_2024 = Provenance(
    id="prov:fleet-economics-2024",
    kind=ProvenanceKind.ILLUSTRATIVE,
    ref="Illustrative internal GPU-hour and chargeback rates (2024)",
    notes="On-demand, spot, and internal chargeback references for fleet orchestration examples.",
    verified="2026-03-06",
)

BARROSO_DATACENTER_ECONOMICS = _lit(
    "prov:barroso-datacenter-economics",
    "Barroso et al. (2018), The Datacenter as a Computer (3rd ed.)",
    url="https://doi.org/10.1007/978-3-031-01761-2",
)

H100_PURCHASE_PRICE_ANCHORS = _est(
    "prov:h100-purchase-price-anchors",
    "MLSysIM H100 purchase-price anchors (one GPU about $30,000; one eight-GPU DGX H100 node about $350,000)",
    notes="Representative 2023-2024 street prices reported in industry press; NVIDIA publishes no list price. Barroso et al. (2018) predates the H100 and supports the costing method, not these prices.",
    verified="2026-12-17",
)

OPENAI_GPT2_RELEASE_2019 = _lit(
    "prov:openai-gpt2-release-2019",
    "Radford et al. (2019), Language Models are Unsupervised Multitask Learners, Secs. 2.2-2.3 and Table 2; Solaiman et al. (2019), Release Strategies and the Social Impacts of Language Models (OpenAI report), Appendix B",
    url="https://cdn.openai.com/GPT_2_August_Report.pdf",
    verified="2026-12-24",
    notes=(
        "Radford et al. Table 2 lists the smallest model as 117M parameters with 12 layers and d_model 768; "
        "Sec. 2.3 gives the 50,257-token vocabulary and the 1024-token context. OpenAI's later report, "
        "Appendix B (Release Timeline), calls the same released model 'small parameter (124M)', the count "
        "used here. The released configuration (openai-community/gpt2 config.json: n_layer 12, n_head 12, "
        "n_embd 768, n_positions 1024, vocab_size 50257) gives 124,439,808 parameters with tied embeddings."
    ),
)

ACCELERATOR_UNIT_COST_ESTIMATES = _est(
    "prov:accelerator-unit-cost-estimates",
    "MLSysIM accelerator purchase-price estimates (Hardware.*.unit_cost and unit_cost_max)",
    notes=(
        "Round-number purchase-price estimates in US dollars for cost-performance examples: "
        "T4 2,500; V100 and V100 PCIe 10,000; A100 15,000; MI300X 15,000; H100 25,000 to 30,000; "
        "H200 35,000; B200 40,000; DGX Spark 3,000 to 5,000; Cerebras CS-3 2,000,000; "
        "GB200 NVL72 3,000,000. The values do not come from the datasheets those entries cite: "
        "the NVIDIA HGX and DGX Spark pages opened on 2026-12-24 print no price. No quote, date, or "
        "list-versus-street basis was recorded when the values were entered; treat them as "
        "order-of-magnitude estimates of roughly 2023 to 2025 street prices. The H100 range "
        "agrees with prov:h100-purchase-price-anchors. Reviewed 2026-12-24; not checked against "
        "a price source."
    ),
    verified="2026-12-24",
)

NVIDIA_HGX_H100_PCF = Provenance(
    id="prov:nvidia-hgx-h100-pcf",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="NVIDIA, HGX H100 Product Carbon Footprint (PCF) Summary",
    url="https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf",
    verified="2026-12-24",
    notes=(
        "Cradle-to-gate footprint of one HGX H100 baseboard with eight H100 GPUs: 1,312 kg CO2e. "
        "Hardware.Cloud.H100.embodied_carbon_kg = 1,312 / 8 = 164, which assigns the whole "
        "baseboard footprint evenly to its eight GPUs."
    ),
)

LUCCIONI_BLOOM_GPU_EMBODIED_2022 = _lit(
    "prov:luccioni-bloom-gpu-embodied-2022",
    "Luccioni, Viguier & Ligozat (2022), Estimating the Carbon Footprint of BLOOM, a 176B Parameter Language Model, Sec. 4.1",
    url="https://arxiv.org/abs/2211.02001",
    verified="2026-12-24",
    notes=(
        "Sec. 4.1: Nvidia did not disclose GPU footprints; 'recent estimates put the lower bound of this "
        "amount at approximately 150 kg of CO2 eq' per GPU, citing Davy (2021). BLOOM trained on A100 "
        "GPUs. Hardware.Cloud.A100.embodied_carbon_kg = 150 is this generic lower-bound estimate, not "
        "an A100 measurement."
    ),
)

ESP32_S3_EMBODIED_CARBON_ESTIMATE = _est(
    "prov:esp32-s3-embodied-carbon-estimate",
    "MLSysIM embodied-carbon estimate for an ESP32-S3 device (Hardware.Tiny.ESP32_S3.embodied_carbon_kg)",
    notes=(
        "5.0 kg CO2e. The Espressif ESP32-S3 product page cited by the entry gives no carbon figure, and no source or "
        "system boundary (chip, module, or finished device) was recorded when the value was entered. "
        "Reviewed 2026-12-24; not checked against a life-cycle assessment."
    ),
    verified="2026-12-24",
)

TPU_V4_POD_ENVELOPE = _est(
    "prov:tpu-v4-pod-envelope",
    "TPU v4 pod envelope: chips and memory from Jouppi et al. (2023), Table 4; pod power an MLSysIM estimate",
    notes=(
        "Table 4 gives a largest-scale configuration of 4,096 chips and 32 GiB of HBM2 per chip (128 TiB per pod). "
        "Zu et al. (2024), Resiliency at Scale (NSDI): 'a cube is a hardware unit with 64 TPU chips arranged in a 4x4x4 3D mesh'. "
        "The 3 MW pod power is an MLSysIM assumption with no published source. Its boundary is unknown. "
        "Jouppi et al. (2023), Table 4, p. 7, report a maximum of 192 W per chip for the ASIC and HBM. "
        "At that maximum, 4,096 chips draw 0.786 MW. The assumed envelope is about 3.81 times that total. "
        "Systems.Pods.TPUv5p_8960 covers chips only. Reviewed 2026-12-24."
    ),
    url="https://arxiv.org/pdf/2304.01433",
    verified="2026-12-24",
)

CAPACITY_LEAD_TIMES = _est(
    "prov:capacity-lead-times",
    "Illustrative datacenter build-out lead times",
    notes="Order-of-magnitude planning anchors for compute-infrastructure analyses.",
)

CARBON_PER_GPU_HR = _est(
    "prov:carbon-per-gpu-hr",
    "Illustrative per-GPU-hour carbon proxy for responsible-AI examples",
    notes="0.16 kg/GPU-hr order-of-magnitude; not a grid-specific intensity calculation.",
)

LIT_TRANSATLANTIC_ROUND_TRIP_CO2 = _est(
    "prov:lit-transatlantic-round-trip-co2",
    "Aviation CO2e factors for long-haul economy passenger travel (DEFRA-class)",
    notes=(
        "Rounded to 1000 kg CO2e for the NY-London round-trip reference anchor; "
        "agency calculators typically report about 900-1100 kg CO2e per economy passenger."
    ),
    verified="2026-05-31",
)

MFU_INFERENCE_BATCHED_LIT = _lit(
    "prov:mfu-inference-batched",
    "Pope et al. (2023); batched inference MFU upper illustrative bound",
    url="https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html",
    notes="0.40 is an upper illustrative bound for large-batch inference, not batch-1.",
)

PHYSICAL_AI_NUMBERS = _est(
    "prov:physical-ai-numbers",
    "Physical AI systems rate hierarchy and engineering orders of magnitude",
    notes=(
        "Standard multi-rate execution bands across deliberative intent (1-5 Hz), "
        "reactive chunk policy (10-50 Hz), safety permission path (1 kHz), and "
        "motor field-oriented current control (10-25 kHz); kinetic blind travel "
        "conversion (1 mm/ms at 1 m/s; 1 cm/ms at 10 m/s; 3 cm/ms at 30 m/s); "
        "edge VLA memory streaming and action chunk amortization."
    ),
    verified="2026-09-22",
)

ISO_26262_ASIL_D = _ds(
    "prov:iso-26262-asil-d",
    "ISO 26262-5:2018 Road vehicles - Functional safety - Part 5: Product development at the hardware level",
    "https://www.iso.org/standard/68387.html",
    verified="2026-09-22",
    notes="ASIL D hardware target probabilistic metric for random hardware failures (PMHF) < 10 FIT (10^-8 / hour).",
)

IEC_61508_SIL_3 = _ds(
    "prov:iec-61508-sil-3",
    "IEC 61508-1:2010 Functional safety of electrical/electronic/programmable electronic safety-related systems",
    "https://webstore.iec.ch/publication/5515",
    verified="2026-09-22",
    notes="SIL 3 high demand / continuous mode probability of dangerous failure per hour (PFH) target 10^-8 to 10^-7 / hour; matches ISO 13849 PL e.",
)

RULE_OF_THREE_SAFETY = _lit(
    "prov:rule-of-three-safety",
    "Hanley, J. A., & Lippman-Hand, A. (1983). If nothing goes wrong, is everything all right? Interpreting zero numerators. JAMA, 249(13), 1743-1745.",
    url="https://doi.org/10.1001/jama.1983.03330370053031",
    verified="2026-09-22",
    notes="Rule of Three: 95% upper confidence bound for a Poisson event rate with zero observed occurrences in n trials is approximately 3/n.",
)

ETHERCAT_STANDARD = _ds(
    "prov:ethercat-standard",
    "ETG.1000 EtherCAT Specification, EtherCAT Technology Group",
    "https://www.ethercat.org",
    verified="2026-09-22",
    notes="Deterministic industrial Ethernet fieldbus with hardware cut-through forwarding, cycle jitter < 1 us, typical cycle times 100 us to 1 ms.",
)

CAN_FD_SPECIFICATION = _ds(
    "prov:can-fd-specification",
    "ISO 11898-1:2015 Road vehicles - Controller area network (CAN) - Part 1: Data link layer and physical signalling",
    "https://www.iso.org/standard/63648.html",
    verified="2026-09-22",
    notes="CAN with Flexible Data-Rate (CAN-FD) up to 5-8 Mbps payload bit rate; non-preemptive arbitration introduces frame queueing and blocking jitter.",
)

THERMAL_CONSTANTS_ELECTROMECHANICAL = _est(
    "prov:thermal-constants-electromechanical",
    "Representative thermal time constants for robotic electromechanical drive trains and compute silicon",
    notes=(
        "Adiabatic silicon junction heating tau ~ 1-10 ms; heat sink convective dissipation "
        "tau ~ 10-60 s; motor stator copper winding Joule heating tau ~ 30-180 s; "
        "motor casing/frame bulk thermal mass tau ~ 10-30 min; lithium-ion battery pack "
        "tau ~ 5-20 min. Values reflect typical orders of magnitude across industrial and mobile robotics."
    ),
    verified="2026-09-22",
)


# ---------------------------------------------------------------------------
# Drivetrain, drive bus, and arm-joint sources.
# ---------------------------------------------------------------------------

# Pilz PNOZ s4 safety relay.
PILZ_PNOZ_S4 = _ds(
    "prov:pilz-pnoz-s4",
    "Pilz GmbH & Co. KG, PNOZ s4 safety relay operating manual 1001742-EN-05, Technical details, Times",
    "https://www.farnell.com/datasheets/1679412.pdf",
    verified="2026-10-20",
    notes=(
        "Delay-on de-energisation with E-STOP: typ. 10 ms, max. 20 ms. Transcribed from the "
        "Times table; the values require confirmation in the "
        "manual."
    ),
)

ZLTECH_ZLLG10ASM800 = _ds(
    "prov:zltech-zllg10asm800",
    "Shenzhen Zhongling Technology (ZLTECH), ZLLG10ASM800-48 V1.0 robot hub motor "
    "drawing and motor parameters (V1.00, 2022-09-26)",
    "https://www.zlingkj.com/Data/zlingkj/upload/file/20240102/ZLLG10ASM800%20V1.0%E5%8F%8C%E5%87%BA%E8%BD%B4.pdf",
    verified="2026-09-28",
    notes=(
        "10-inch direct-drive BLDC hub motor for AGV/AMR drive wheels, no gearbox. "
        "Motor-parameter table: outer (wheel) diameter 266 +/- 2 mm; 48 VDC rated; "
        "20 N m rated torque at 8.5 A; 60 N m peak torque at 25 A peak current; "
        "150 rpm rated, 180 rpm peak speed; 20 pole pairs; line resistance "
        "0.7 ohm +/- 10 percent; line inductance 1.885 mH +/- 10 percent; back-EMF "
        "constant 0.262 V/rpm +/- 10 percent; 9.5 kg; maximum load 300 kg per two "
        "motors; ambient -20 to +40 C. The table does not publish rotor inertia "
        "(needs source). Torque constant is derived as 60 N m / 25 A = 2.4 N m/A. "
        "Cross-check: 0.262 V/rpm x 180 rpm = 47.2 V, the rated bus, so the "
        "back-EMF constant is a line-to-line value compared directly with the DC bus."
    ),
)


MIR250_BATTERY = _ds(
    "prov:mir250-specifications",
    "Mobile Industrial Robots, MiR250 Specifications (2025-04-14)",
    "https://ai.motion.com/wp-content/uploads/2025/10/MiR250-Specifications-2.99.pdf",
    verified="2026-09-28",
    notes=(
        "Reference 48 V-class AMR (94 kg robot, 250 kg payload, 2.0 m/s). Battery: "
        "lithium-ion, 47.7 V nominal, minimum 42 V, maximum 54 V, 1.63 kWh (34.2 Ah). "
        "Floor-to-wheel friction coefficient 0.60-0.80; clean and dry floors; design "
        "based on ISO 3691-4 (with listed exceptions) and ISO 13849-1. Used as the "
        "source of the running machine's drive-bus voltage envelope."
    ),
)

MEANWELL_DDR240 = _ds(
    "prov:meanwell-ddr-240",
    "MEAN WELL DDR-240 series 240 W DIN-rail DC-DC converter specification (DDR-240C-24, 48 V input)",
    "https://www.meanwell.com/Upload/PDF/DDR-240/DDR-240-spec.pdf",
    verified="2026-09-28",
    notes=(
        "DDR-240C-24 (48 V in, 24 V out): continuous input 33.6-67.2 VDC; 100 ms "
        "ride-through 28.8-33.6 VDC; input under-voltage lockout ON >= 33.6 V, "
        "OFF <= 33 V; typical efficiency 91 percent. Used as the 48-to-24 V converter "
        "feeding the control electronics; its 33 V turn-off is the drive bus's "
        "undervoltage threshold and its 67.2 V continuous maximum bounds the clamp."
    ),
)

TQ_ROBODRIVE_ILM = _ds(
    "prov:tq-robodrive-ilm",
    "TQ-RoboDrive ILM series frameless servo kits data sheet (Rev. 0414)",
    "https://www.tq-group.com/filedownloads/files/products/robodrive/data-sheets/en/DRVA_DB_Servo-Kits_ILM_EN_Rev0414_Web.pdf",
    verified="2026-09-28",
    notes=(
        "ILM 70x18, star-serial winding: 48 V rated, 1.25 N m rated torque, "
        "4.05 N m peak torque (20 percent deviation from linearity), 6.7 A rated "
        "current, torque constant 187 mNm/A, motor constant 0.266 N m/sqrt(W), "
        "terminal resistance 660 mOhm and inductance 1,460 uH at 20 C, rotor inertia "
        "0.321 kg cm^2, 10 pole pairs, 330 g. The rated copper loss (22.2 W) equals "
        "(3/2) I_r^2 (R_TT / 2), so the rated current is the amplitude-invariant "
        "(peak phase) current. The data sheet states that thermal behavior depends "
        "strongly on the installation, so no thermal resistance or capacitance is "
        "published (needs source). The ILM line derives from DLR drive engineering."
    ),
)

HARMONIC_DRIVE_CSG_2UH_ENGINEERING = _ds(
    "prov:harmonic-drive-csg-2uh-engineering-data",
    "Harmonic Drive AG, Engineering Data CSG-2UH Units (1019642, 12/2014), Tables 10.1 and 10.2",
    "https://innodrive.ru/upload/iblock/387/pv21y3bafuu4i675xna8v70s8naalpa2.pdf",
    verified="2026-09-28",
    notes=(
        "Distributor-hosted copy of the Harmonic Drive AG document; the torque "
        "ratings match harmonicdrive.net's CSG-25-50-2UH product page. "
        "CSG-25-2UH, ratio 50: repeatable peak torque 127 N m, average torque 72 N m, "
        "rated torque 51 N m, momentary peak 242 N m; moment of inertia at the input "
        "0.413e-4 kg m^2; 1.5 kg. CSG-17-2UH, ratio 50: 44 N m repeatable peak, 21 N m "
        "rated, 0.079e-4 kg m^2, 0.68 kg. CSG-20-2UH, ratio 100: 107 N m, 52 N m, "
        "0.193e-4 kg m^2, 0.98 kg. A gear unit has no winding: the registry's "
        "internal_resistance and max_current are teaching assumptions. The 15 A limit for CSG-20-100 "
        "is an MLSysIM motor assumption with no published source. A current rating requires a specified motor "
        "and drive. Table 10.2, p. 10, gives 52 N m rated and 107 N m repeatable peak torque for "
        "CSG-20-2UH at ratio 100. Efficiency varies with load, speed, and temperature "
        "(Section 4.4)."
    ),
)

FRANKA_CLASS_STRAIN_WAVE_JOINT = _est(
    "prov:franka-class-strain-wave-joint",
    "Panda-class strain-wave joint stand-in: Harmonic Drive CSG-25-50-2UH with a "
    "TQ-RoboDrive ILM 70x18 frameless motor",
    notes=(
        "Franka does not publish the Panda's joint motor or gear parameters; its "
        "datasheet gives 87 N m peak torque on axes 1-4 and a harmonic-drive "
        "transmission with joint torque sensing. The stand-in pairs sourced parts of "
        "that class: the CSG-25-50 (127 N m repeatable peak covers 87 N m) and the "
        "smallest ILM whose peak torque through 50:1 covers the gear's repeatable "
        "peak (ILM 70x18: 4.05 N m x 50 = 202 N m; the ILM 70x10 gives 106 N m). "
        "Rotor inertia at the motor shaft = ILM rotor 0.321e-4 + CSG-25 input "
        "0.413e-4 = 0.734e-4 kg m^2. The pairing is a choice; each value is sourced."
    ),
    verified="2026-09-28",
)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
_V = "2026-09-28"


def _report(id: str, ref: str, url: str, *, notes: str | None = None) -> Provenance:
    """Creates a Provenance object for an industry / government report."""
    return Provenance(
        id=id,
        kind=ProvenanceKind.INDUSTRY_REPORT,
        ref=ref,
        url=url,
        verified=_V,
        notes=notes,
    )


# --- Training-state accounting ---
ZERO_MIXED_PRECISION_ADAM_ACCOUNTING = _lit(
    "prov:rajbhandari-zero-2020",
    "Rajbhandari et al. (2020), ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
    url="https://arxiv.org/abs/1910.02054",
    verified=_V,
    notes=(
        "Mixed-precision Adam model state = 2 (FP16 weights) + 2 (FP16 gradients) + K=12 "
        "(FP32 master weights + Adam m and v) = 16 bytes/parameter. A resumable checkpoint "
        "omits the gradients: 16 - 2 = 14 bytes/parameter."
    ),
)
PATTERSON_CARBON_2021 = _lit(
    "prov:patterson-carbon-2021",
    "Patterson et al. (2021), Carbon Emissions and Large Neural Network Training",
    url="https://arxiv.org/abs/2104.10350",
    verified=_V,
    notes=(
        "GPT-3 training (Table 4 / App. A): 10,000 V100 GPUs (NVIDIA-suggested count), "
        "24.6 TFLOP/s per GPU measured by OpenAI, ~14.8 days derived, 330 W system power "
        "per GPU, PUE 1.10, 1,287 MWh, 552.1 tCO2e (net, metric tonnes)."
    ),
)

# --- Model papers ---
DUBEY_LLAMA3_2024 = _lit(
    "prov:dubey-llama3-2024",
    "Dubey et al. (2024), The Llama 3 Herd of Models",
    url="https://arxiv.org/abs/2407.21783",
    verified=_V,
    notes=(
        "Sec. 3.3: 405B trained on up to 16K H100 GPUs; Table 4: 43% BF16 MFU on 8,192 GPUs, "
        "41% on 16,384 GPUs; Sec. 3.3.4: 54-day snapshot with 466 job interruptions "
        "(47 planned, 419 unexpected), >90% effective training time, manual intervention "
        "required only three times."
    ),
)
# Model-training lecture sources (LoRA memory, the Llama 3.1
# model card's compute table, the OPT-175B logbook).
DOSOVITSKIY_VIT_2021 = _lit(
    "prov:dosovitskiy-vit-2021",
    "Dosovitskiy et al. (2021), An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    url="https://arxiv.org/abs/2010.11929",
    verified=_V,
    notes="ViT-L/16: 307M parameters; 87.76% ImageNet top-1 after JFT-300M pre-training (Table 2).",
)
TAN_EFFICIENTNET_2019 = _lit(
    "prov:tan-efficientnet-2019",
    "Tan & Le (2019), EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
    url="https://arxiv.org/abs/1905.11946",
    verified=_V,
    notes=(
        "Table 2 of arXiv v5 (paper FLOPS count multiply-adds): B0 5.3M parameters, 0.39B FLOPS, "
        "77.1% ImageNet top-1; B4 19M, 4.2B, 82.9%; B7 66M, 37B, 84.3%. The ICML 2019 version "
        "(v1-v3) printed 76.3% (B0), 82.6% (B4), and 84.4% (B7)."
    ),
)
TORCHVISION_RESNET50_V1_WEIGHTS = _lit(
    "prov:torchvision-resnet50-v1-weights",
    "PyTorch torchvision documentation, ResNet50_Weights.IMAGENET1K_V1",
    url="https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html",
    verified="2026-12-22",
    notes="ImageNet-1K acc@1 76.13; the weights that closely reproduce the original paper's result.",
)
HOWARD_MOBILENETV3_2019 = _lit(
    "prov:howard-mobilenetv3-2019",
    "Howard et al. (2019), Searching for MobileNetV3",
    url="https://arxiv.org/abs/1905.02244",
    verified=_V,
    notes="MobileNetV3-Large 1.0: 5.4M parameters, 219M multiply-adds, 75.2% ImageNet top-1 (Table 3).",
)

# --- Cited training runs (Literature.TrainingRuns) ---
KRIZHEVSKY_ALEXNET_2012 = _lit(
    "prov:krizhevsky-alexnet-2012",
    "Krizhevsky, Sutskever & Hinton (2012), ImageNet Classification with Deep Convolutional Neural Networks",
    url="https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html",
    verified=_V,
    notes="Trained for five to six days on two NVIDIA GTX 580 3GB GPUs.",
)
NARAYANAN_MEGATRON_2021 = _lit(
    "prov:narayanan-megatron-2021",
    "Narayanan et al. (2021), Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM",
    url="https://arxiv.org/abs/2104.04473",
    verified=_V,
    notes="1T-parameter model on 3,072 A100 GPUs at 502 PFLOP/s aggregate, 52% of theoretical peak per GPU.",
)
GOYAL_IMAGENET_1HR_2017 = _lit(
    "prov:goyal-imagenet-1hr-2017",
    "Goyal et al. (2017), Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour",
    url="https://arxiv.org/abs/1706.02677",
    verified=_V,
    notes="ResNet-50 on ImageNet in one hour on 256 GPUs with a minibatch of 8,192 images.",
)
ZHANG_OPT_2022 = _lit(
    "prov:zhang-opt-2022",
    "Zhang et al. (2022), OPT: Open Pre-trained Transformer Language Models",
    url="https://arxiv.org/abs/2205.01068",
    verified=_V,
    notes=(
        "OPT-175B trained on 992 80GB A100 GPUs at up to 147 TFLOP/s per GPU. Hardware "
        "failures caused at least 35 manual restarts and the cycling of over 100 hosts over "
        "2 months; the authors estimate 70+ additional automatic restarts (Sec. 2.5)."
    ),
)
MICROSOFT_OPENAI_SUPERCOMPUTER_2020 = _report(
    "prov:microsoft-openai-supercomputer-2020",
    "Microsoft (2020), Microsoft announces new supercomputer, lays out vision for future AI work",
    "https://news.microsoft.com/source/features/ai/openai-azure-supercomputer/",
    notes="Azure supercomputer built for OpenAI: more than 285,000 CPU cores and 10,000 GPUs.",
)
TOUVRON_LLAMA_2023 = _lit(
    "prov:touvron-llama-2023",
    "Touvron et al. (2023), LLaMA: Open and Efficient Foundation Language Models",
    url="https://arxiv.org/abs/2302.13971",
    verified=_V,
    notes="The 65B model was trained on 2,048 A100 80GB GPUs.",
)
DEEPSEEK_V3_TRAINING_CLUSTER = _lit(
    "prov:deepseek-v3-training-cluster-2024",
    "DeepSeek-AI (2024), DeepSeek-V3 Technical Report",
    url="https://arxiv.org/abs/2412.19437",
    verified=_V,
    notes="DeepSeek-V3 was trained on a cluster of 2,048 NVIDIA H800 GPUs.",
)



# --- Hardware additions ---
HOPPER_MICROBENCHMARK_LATENCY = _lit(
    "prov:luo-hopper-microbenchmark-2024",
    "Luo et al. (2024), Benchmarking and Dissecting the Nvidia Hopper GPU Architecture",
    url="https://arxiv.org/abs/2402.13499",
    verified=_V,
    notes=(
        "Table IV (H800 PCIe, Hopper): shared memory 29.0 cycles, L1 40.7, L2 263.0, "
        "global 478.8 cycles; max clock 1,755 MHz (Table III). Nanosecond values are "
        "derived as cycles / 1.755 GHz. Re-verified 2026-10-20 from the arXiv v1 PDF: "
        "Table IV row 'Global 541.5 466.3 478.8' (RTX4090, A100, H800); Sec. III-A-4 "
        "allocates 'a global memory that exceeds the L2 size' for the latency test. "
        "The H800 PCIe uses HBM2e (Table III)."
    ),
)
DEAN_NUMBERS_EVERYONE_SHOULD_KNOW = _lit(
    "prov:dean-ladis-2009-numbers",
    "Dean (2009), \"Designs, Lessons and Advice from Building Large Distributed Systems\", "
    "LADIS 2009 keynote, slide \"Numbers Everyone Should Know\"",
    url="https://www.cs.cornell.edu/projects/ladis2009/talks/dean-keynote-ladis2009.pdf",
    verified="2026-10-20",
    notes=(
        "Quoted from the slide: 'Main memory reference 100 ns' (same slide: 'L1 cache "
        "reference 0.5 ns', 'L2 cache reference 7 ns'). A CPU main-memory (host DRAM) "
        "reference; an order-of-magnitude figure, not a per-part measurement."
    ),
)
LITHOGRAPHY_RETICLE_FIELD = _conv(
    "prov:lithography-reticle-field",
    "Standard 26 mm x 33 mm full-field exposure of 4x-reduction steppers/scanners (DUV and 0.33-NA EUV)",
    notes="Area 858 mm^2 is derived (26 x 33). Sets the maximum single-die size without stitching.",
)
PANASONIC_CR2032_DATASHEET = _ds(
    "prov:panasonic-cr2032-datasheet",
    "Panasonic Energy Co., Ltd., CR2032 CR Coin-type Lithium Battery, product datasheet (as of February 2026)",
    "https://energy.panasonic.com/dam/master/pdf/en/datasheet/lithium/CR2032_Datasheet_EN.pdf",
    verified="2026-10-30",
    notes=("Read 2026-10-30: nominal voltage 3 V; nominal capacity 225 mAh; continuous drain 0.2 mA; "
           "diameter (max.) 20.0 mm, height (max.) 3.2 mm; weight approx. 2.8 g; operating temperature "
           "-30 to +85 C. Lithium manganese dioxide chemistry. Some distributor listings round to "
           "220 mAh; the manufacturer rating is 225 mAh."),
)
ST_STM32F407_DATASHEET = _ds(
    "prov:st-stm32f407-datasheet",
    "STMicroelectronics STM32F405xx/STM32F407xx datasheet (DS8626)",
    "https://www.st.com/resource/en/datasheet/stm32f407vg.pdf",
    verified=_V,
    notes=(
        "Arm Cortex-M4 with FPU at up to 168 MHz; up to 1 MB Flash; 192 KB SRAM including "
        "64 KB core-coupled memory. peak_flops (1 single-precision FLOP per cycle) and "
        "memory.bandwidth (32-bit AHB at 168 MHz) are derived, not datasheet figures."
    ),
)
DGX_H100_USER_GUIDE_PHYSICAL = _ds(
    "prov:nvidia-dgx-h100-user-guide-physical",
    "NVIDIA DGX H100/H200 User Guide: hardware overview and physical specifications",
    "https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html",
    verified=_V,
    notes="Four third-generation NVSwitch chips; 18 fourth-generation NVLink links per GPU; system weight 287.6 lb (130.45 kg).",
)

DGX_H100_USER_GUIDE_POWER = _ds(
    "prov:nvidia-dgx-h100-user-guide-power",
    "NVIDIA DGX H100/H200 User Guide: hardware overview, power supplies and networking",
    "https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html",
    verified="2026-09-29",
    notes=("Six 3.3 kW PSUs (3300 W @ 200-240 V, 16 A) in 4+2 redundancy; 10.2 kW max system power; "
           "runs at reduced performance on three PSUs, boots only with at least three. Networking: eight "
           "single-port ConnectX-7 InfiniBand cards (compute) plus two dual-port ConnectX-7 Ethernet cards "
           "(storage/in-band); nics_per_node counts only the eight compute cards."),
)

DGX_A100_USER_GUIDE_POWER = _ds(
    "prov:nvidia-dgx-a100-user-guide-power",
    "NVIDIA DGX A100 User Guide: hardware overview, power specifications and N+N redundancy",
    "https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html",
    verified="2026-09-29",
    notes=("Six 3 kW PSUs (3000 W @ 200-240 V, 16 A) in 3+3 redundancy; full power on any three; "
           "6.5 kW max system power (also DGX A100 datasheet 'System Power Usage 6.5kW max'); boots on "
           "two PSUs with GPUs unavailable; NVIDIA directs a shutdown to replace faulty PSUs. "
           "nics_per_node counts the eight single-port compute ConnectX cards; the dual-port storage "
           "cards are excluded."),
)

DGX_B200_USER_GUIDE_POWER = _ds(
    "prov:nvidia-dgx-b200-user-guide-power",
    "NVIDIA DGX B200 User Guide: hardware overview, power specifications and PSU redundancy",
    "https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html",
    verified="2026-09-29",
    notes=("Six 3.3 kW PSUs (3300 W @ 200-240 V, 16 A) in 5+1 redundancy; 14.3 kW max system power; "
           "with 5 PSUs no effect (1,000 W per GPU), with 4 or 3 PSUs reduced performance (800 W per "
           "GPU), boots only with at least three. nics_per_node counts the eight single-port ConnectX-7 "
           "compute cards; the two dual-port BlueField-3 DPUs are excluded."),
)

# --- Composed systems ---
NVIDIA_DGX_SUPERPOD_H100_RA = _ds(
    "prov:nvidia-dgx-superpod-h100-ra",
    "NVIDIA DGX SuperPOD Reference Architecture (DGX H100)",
    "https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/",
    verified=_V,
    notes="One scalable unit (SU) = 32 DGX H100 nodes (256 GPUs) on an NDR 400 Gb/s InfiniBand compute fabric.",
)
META_GENAI_INFRA_2024 = _report(
    "prov:meta-genai-infrastructure-2024",
    "Meta Engineering (2024), Building Meta's GenAI Infrastructure",
    "https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/",
    notes=(
        "Two 24,576-GPU H100 clusters on Grand Teton (8 GPUs per server): one on a 400 Gb/s "
        "RoCE fabric, one on NVIDIA Quantum-2 400 Gb/s InfiniBand."
    ),
)
META_RSC_2022 = _report(
    "prov:meta-rsc-2022",
    "Meta AI (2022), Introducing the AI Research SuperCluster",
    "https://ai.meta.com/blog/ai-rsc/",
    notes="Full build-out: 16,000 A100 GPUs in DGX A100 systems (2,000 nodes) on a 200 Gb/s InfiniBand fabric.",
)
FABRIC_OVERSUBSCRIPTION_PROFILES = _est(
    "prov:fabric-oversubscription-profiles",
    "Reference 2:1 and 4:1 oversubscribed fat-tree profiles",
    notes="Documented teaching profiles: an NDR fabric with 2:1 or 4:1 leaf downlink-to-uplink oversubscription; no single field source.",
    verified=_V,
)

# --- Economics ---
NETWORK_CABLING_PRICES_2024 = _est(
    "prov:network-cabling-prices-2024",
    "Illustrative 400G-class link-media prices (DAC, AOC, optical module)",
    notes="Documented teaching assumption: ~$50 per DAC, ~$500 per AOC or per pluggable optical module (two modules per optical link); order-of-magnitude list prices, not a vendor quote.",
    verified=_V,
)
ML_ENGINEER_LOADED_RATE = _est(
    "prov:ml-engineer-loaded-rate",
    "Illustrative fully loaded ML engineer cost per hour",
    notes="Documented teaching assumption: $150/hour fully loaded (salary, benefits, overhead); no field source.",
    verified=_V,
)
CLOUD_COMMITMENT_DISCOUNT_RANGES = _est(
    "prov:cloud-commitment-discount-ranges",
    "Illustrative public-cloud spot and reserved discount ranges versus on-demand",
    notes="Documented teaching ranges: spot/preemptible 60-90% off on-demand; 1-3 year reserved/committed 40-60% off. Providers advertise 'up to' figures; realized discounts vary by region and instance.",
    verified=_V,
)
CLOUD_PREEMPTION_NOTICE = _ds(
    "prov:cloud-preemption-notice",
    "AWS EC2 Spot Instance interruption notices; Google Cloud preemptible VM instances",
    "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html",
    verified=_V,
    notes="AWS Spot gives a two-minute interruption notice; Google Cloud preemptible/Spot VMs give 30 seconds (https://cloud.google.com/compute/docs/instances/preemptible).",
)
SCHEDULER_PREEMPTION_CASE_STUDY = _est(
    "prov:scheduler-preemption-case-study",
    "Reference scheduler/preemption goodput loss for a shared 100K-GPU fleet case study",
    notes="Documented teaching assumption: 17% of fleet time lost to scheduling and preemption; with the four OVERHEAD_BUDGETS fractions it sums to a 0.60 goodput ratio.",
    verified=_V,
)
GPT3_TRAINING_COST_EST = _est(
    "prov:gpt3-training-cost-estimate",
    "Lambda Labs (2020), OpenAI's GPT-3 Language Model: A Technical Overview (~$4.6M on V100 cloud instances)",
    url="https://lambdalabs.com/blog/demystifying-gpt-3",
    notes="Third-party estimate at 2020 cloud prices; OpenAI did not disclose the training cost.",
    verified=_V,
)
EPA_WATERSENSE_HOUSEHOLD = _est(
    "prov:epa-watersense-household",
    "US EPA WaterSense: average American family uses more than 300 gallons of water per day at home",
    url="https://www.epa.gov/watersense/how-we-use-water",
    notes="300 gal/day x 365 = ~414,000 L/year; the 380,000-450,000 L band brackets that household figure.",
    verified=_V,
)

# --- Reusable scenario anchors (ReferenceStats) ---
RECOMMENDER_AT_SCALE_PROFILE = _est(
    "prov:recommender-at-scale-profile",
    "Reference industrial recommender serving profile (DLRM-class)",
    notes=(
        "Documented teaching assumption: 100 ms P99 end-to-end SLO, embedding tables of at "
        "least 10 TB, 10^7 QPS platform traffic, a 100 TB platform-wide resident embedding "
        "footprint across many models, and a 10-trillion-identifier entity catalog. "
        "Architecture per Naumov et al. (2019)."
    ),
    verified=_V,
)
LOCAL_COMPUTE_EFFICIENCY_ASSUMPTION = _est(
    "prov:local-compute-efficiency-assumption",
    "Reference per-accelerator compute efficiency for large-model training",
    notes="Documented teaching assumption: 45% of peak achieved per accelerator before communication losses; no field source.",
    verified=_V,
)
DATA_PARALLEL_SCALING_SCENARIO = _est(
    "prov:data-parallel-scaling-scenario",
    "Reference single-node data-parallel scaling scenario (GPT-2 class)",
    notes="Documented teaching assumption: 1.8 s single-GPU step, 16 samples per GPU, 25 h single-GPU training time; no field source.",
    verified=_V,
)
COLLECTIVE_COMMUNICATION_SCENARIO = _est(
    "prov:collective-communication-scenario",
    "Reference collective-communication scenario",
    notes="Documented teaching assumption: 1 GB gradient buffer per AllReduce and a 100,000-step training run; no field source.",
    verified=_V,
)
NETWORK_ECONOMICS_SCENARIO = _est(
    "prov:network-economics-scenario",
    "Reference cluster network-economics scenario",
    notes="Documented teaching assumption: $300M cluster capex, 30% of step time in communication, 5 GB per-GPU gradient payload; no field source.",
    verified=_V,
)
CLUSTER_TCO_SCENARIO = _est(
    "prov:cluster-tco-scenario",
    "Reference build-vs-buy cluster TCO scenario (1K and 10K GPU)",
    notes="Documented teaching assumption: network, facility, opex, and staffing line items for 1K- and 10K-GPU clusters; no field source.",
    verified=_V,
)
FACILITY_SCALE_ANCHORS = _est(
    "prov:facility-scale-anchors",
    "Reference datacenter facility scale anchors",
    notes="Documented teaching anchors: ~100 MW hyperscale AI campus; 10 MW reference IT load; order-of-magnitude only.",
    verified=_V,
)
CARBON_PLACEMENT_SCENARIO = _est(
    "prov:carbon-placement-scenario",
    "Reference carbon-aware placement scenario",
    notes="Documented teaching assumption: a 10,000 MWh training run used to compare grid siting; no field source.",
    verified=_V,
)
MIDSCALE_TRAINING_CARBON_SCENARIO = _est(
    "prov:midscale-training-carbon-scenario",
    "Reference mid-scale training carbon scenario (7B model, 64 A100s)",
    notes="Documented teaching assumption: a 14-day run on a 64-GPU A100 lab cluster; no field source.",
    verified=_V,
)


# ---------------------------------------------------------------------------
# Scaling-efficiency tiers.
# ---------------------------------------------------------------------------
SCALING_EFFICIENCY_REFERENCE_JOB_MODELED = Provenance(
    id="prov:scaling-efficiency-reference-job-modeled",
    kind=ProvenanceKind.DERIVED,
    ref="MLSysIM DistributedModel sweep of Scenarios.DenseLLMPretrainingReference on Systems.Clusters.Training_1K_NDR",
    notes=(
        "GPT-3 175B on DGX H100 + NDR InfiniBand (matching the 8,192-GPU "
        "Frontier_8K step); TP8 x PP8 (64-GPU replica); fixed global batch "
        "1,536 sequences (Brown et al. 2020 Table 2.1), one sequence per micro-batch, overlap_comm=True, "
        "efficiency=LocalComputeEfficiency 0.45, fp16. Including per-microbatch TP startup and TP fill/drain, "
        "the raw tiers are 0.8670 (256), 0.8113 (1,024), 0.5069 (8,192), "
        "rounded to 2 dp. Published "
        "strong-scaling retention is higher with larger batch and interleaved pipelines: MegaScale Table 2 "
        "is 0.90 from 256 to 1,024 and 0.93 from 3,072 to 12,288 GPUs."
    ),
    verified="2026-12-10",
)

# --- Accelerator life cycle ---
GOOGLE_SEARCH_VOLUME_2025 = _lit(
    "prov:google-search-volume-2025",
    "Srinivasan (2025), AI, personalization and the future of shopping (Google, The Keyword, 3 March 2025)",
    url="https://blog.google/products/ads-commerce/ai-personalization-and-the-future-of-shopping/",
    verified="2026-10-13",
    notes="'We already see more than 5 trillion searches on Google annually.' Daily figure = 5e12 / 365, a lower bound.",
)

# --- Fleet scheduling scenarios ---
# Shared scenario anchors for the orchestration and performance-engineering
# examples, registered so every reader computes from one source instead of
# copying the values by hand.
FORCED_PREEMPTION_SCENARIO = _est(
    "prov:forced-preemption-scenario",
    "Reference forced-preemption scenario for a low-priority training job on a shared fleet",
    notes=(
        "Documented teaching assumption: a forced (non-graceful) preemption discards 15 minutes of "
        "work since the last durable checkpoint (half of a 30-minute checkpoint interval), and a "
        "low-priority job with no preemption budget is struck 12 times a day. Relaunch, checkpoint "
        "reload, and warmup are not part of this record: they come from "
        "Systems.Reliability.Recovery.cold_restart_time(), the same cold-restart steps as a failure "
        "recovery, without failure detection because the scheduler initiates the stop."
    ),
    verified="2026-10-15",
)
SPOT_INTERRUPTION_SCENARIO = _est(
    "prov:spot-interruption-scenario",
    "Reference spot-capacity interruption scenario for a large training job on slow storage",
    notes=(
        "Documented teaching assumption: each spot reclamation costs a 15-minute graceful checkpoint "
        "to slow (object-class) storage plus 30 minutes to reacquire capacity, restart, and reload, "
        "after every 2 hours of retained progress. Slower than the cluster recovery budget "
        "(Systems.Reliability.Recovery) because the capacity is re-provisioned and the checkpoint "
        "path is not the cluster's parallel file system."
    ),
    verified="2026-10-15",
)
ELASTIC_RESIZE_SCENARIO = _est(
    "prov:elastic-resize-scenario",
    "Reference elastic-resize decision scenario (128/256/512 GPUs over a 24-hour window)",
    notes=(
        "Documented teaching assumption: relative throughput 1.0, 1.8, and 3.2 epochs/hour at 128, "
        "256, and 512 GPUs (90 and 80 percent scaling efficiency against 128); the full 512-GPU "
        "allocation frees after a 4-hour queue wait; one resize costs 10 minutes to checkpoint, "
        "reshard, and restart; 24-hour comparison window."
    ),
    verified="2026-10-15",
)
UTILIZATION_TIERS_SCENARIO = _est(
    "prov:utilization-tiers-scenario",
    "Reference allocated/active/productive capacity tiers for one team's allocation",
    notes=(
        "Documented teaching assumption: 500 GPUs allocated, 350 active-device equivalents, and 280 "
        "device-equivalents of useful work at the job's fault-free step rate (time averages)."
    ),
    verified="2026-10-15",
)
FLEET_UTILIZATION_SNAPSHOT_SCENARIO = _est(
    "prov:fleet-utilization-snapshot-scenario",
    "Reference shared-fleet utilization snapshot (assigned, incomplete-gang, input-wait shares)",
    notes=(
        "Documented teaching assumption: 80 percent of in-service capacity assigned to jobs, of which "
        "15 percent of the fleet sits in gangs still waiting for members and another 5 percent sits "
        "in complete allocations waiting for input."
    ),
    verified="2026-10-15",
)

# --- Incident investigation reports ---

# --- Agent task horizon ---
METR_TIME_HORIZON_V1_1 = _lit(
    "prov:metr-time-horizon-v1-1",
    "METR, Time Horizon v1.1 benchmark results; Kwa et al. (2025), Measuring AI Ability to "
    "Complete Long Software Tasks, arXiv:2503.14499",
    url="https://metr.org/assets/benchmark_results_1_1.yaml",
    verified="2026-10-12",
    notes=(
        "Stated 2023-on doubling time of the 50% time horizon: 128.744 days (CI 104.4-158.0), "
        "fit on frontier models with p50 at or below 16 h."
    ),
)

# --- Model calls and agent trajectories ---

# --- Collective communication ---

# --- Silent degradation evidence ---

# --- Deployment-tier field figures ---
# --- Spaceflight anomaly inquiries ---
# --- Workload-aware cluster schedulers ---

# --- Diabetic retinopathy screening and distribution shift ---
TORCHVISION_0_28_PARAMETER_COUNTS = Provenance(
    id="prov:torchvision-0-28-parameter-counts",
    kind=ProvenanceKind.DERIVED,
    ref="Parameter counts of torchvision 0.28.0 model constructors (torch 2.13.0)",
    url="https://github.com/pytorch/vision",
    verified="2026-10-20",
    notes=("Counted by building each architecture without weights and summing p.numel() over its "
           "parameters (count_params.py); default "
           "1000-class ImageNet heads."),
)

# --- Test-time compute results ---


# --- Context engineering: long-context use, summaries, prefix caching ---

# --- Published vision-language-action systems ---

# --- Data engineering: wake-word benchmarks, annotation times, Speech Commands ---
SPEECH_COMMANDS_V2_CARD = _report(
    "prov:speech-commands-v002-hf-card",
    "Hugging Face dataset card google/speech_commands, config v0.02 (rev. 57ba463); Warden (2018), "
    "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition, arXiv:1804.03209",
    "https://huggingface.co/datasets/google/speech_commands",
    notes="Split sizes from the card's dataset_info: train 84,848, validation 9,982, test 4,890 clips.",
)


# --- Data delivery and drift: measured pipelines, files, and releases ---
EVIDENTLY_DEFAULT_STATTESTS = Provenance(
    id="prov:evidently-default-stattests-v0-7-23",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Evidently v0.7.23 (Apache 2.0), src/evidently/legacy/calculations/stattests/: registry.py "
        "_get_default_stattest, ks_stattest.py, wasserstein_distance_norm.py",
    url="https://github.com/evidentlyai/evidently/tree/v0.7.23/src/evidently/legacy/calculations/stattests",
    verified="2026-10-18",
    notes="Numerical features: two-sample K-S at 1,000 or fewer reference rows (drift when p <= 0.05), normed "
          "Wasserstein distance above (drift when distance / reference sd >= 0.1).",
)

# Fleet efficiency
NSIGHT_TRACE_VOLUME_SCENARIO = _est(
    "prov:nsight-trace-volume-scenario",
    "Reference Nsight Systems trace volume per GPU for a short profiling window",
    notes=("Documented teaching assumption: a 5-second Nsight Systems trace of one training GPU, "
           "with CUDA, NVTX, and NCCL ranges, is about 500 MB."),
    verified="2026-10-20",
)

# --- Retrieval from long-term memory: agents, poisoning, a tribunal record ---

# --- Robot demonstration data: dated systems, interventions, recorders ---

# Agent sandboxes


# --- On-device and federated learning results ---

# --- Robot policy training: sim-to-real, parallel simulation, on-robot RL ---

# --- Network architectures ---


# --- ML operations at scale: platforms, data validation, outages, SLO alerting ---
GOOGLE_SRE_SLO_ALERTING = Provenance(
    id="prov:google-sre-workbook-slo-alerting",
    kind=ProvenanceKind.INDUSTRY_REPORT,
    ref="Google, The Site Reliability Workbook (2018), ch. 5, Alerting on SLOs, multiwindow multi-burn-rate table",
    url="https://sre.google/workbook/alerting-on-slos/",
    verified="2026-10-20",
    notes=("For a 99.9 percent SLO over 30 days: page on burn rate 14.4 over 1 hour (2 percent of the budget) "
           "or 6 over 6 hours (5 percent); open a ticket on burn rate 1 over 3 days (10 percent)."),
)

# --- Network architectures, part 2: attention, decode, recommenders ---
CRITEO_KAGGLE_DATASET = _lit(
    "prov:criteo-kaggle-2014",
    "Criteo Display Advertising Challenge dataset (Kaggle, 2014), as used by Naumov et al. (2019), DLRM",
    url="https://arxiv.org/abs/1906.00091",
    verified="2026-10-20",
    notes="Each example has 13 integer (dense) features and 26 categorical features.",
)

# ML compilers and fused kernels

# Attacks on and defenses of learned systems.

# --- Robustness studies: physical attacks, FGSM, calibration, jailbreaks, backdoors ---
# Values transcribed from the cited tables as the Robust AI lecture quotes them.


# --- Closed-loop evaluation sources ---

# --- Sensor perception sources ---
KITTI_GEIGER_2013 = _lit(
    "prov:kitti-geiger-2013",
    "Geiger, Lenz, Stiller, and Urtasun, Vision meets Robotics: The KITTI Dataset, "
    "International Journal of Robotics Research 32(11), 2013",
    url="https://www.cvlibs.net/publications/Geiger2013IJRR.pdf",
    verified="2026-10-20",
    notes=("Sensor setup (Sec. II): Velodyne HDL-64E rotating 3D laser scanner, 10 Hz, 64 beams, "
           "field of view 360 deg horizontal and 26.8 deg vertical, range 120 m."),
)


# --- Responsible AI sources ---












# --- Failure-recovery sources ---






# --- Coordinating several agents ---



# --- Robot odometry, mapping, and tracking results ---



# --- Grounded intent sources ---

# --- Data selection: pruning, deduplication, echoing, and labels ---

# --- Training footprints and lifecycle carbon ---
LLAMA31_MODEL_CARD_EMISSIONS = _ds(
    "prov:llama31-model-card-emissions",
    "Meta, Llama 3.1 model card (meta-llama/llama-models, models/llama3_1/MODEL_CARD.md), "
    "Training Greenhouse Gas Emissions table",
    "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md",
    verified="2026-10-20",
    notes=("Llama 3.1 405B row: 30.84M training GPU-hours at 700 W (H100-80GB TDP), 8,930 t CO2eq "
           "location-based, 0 t market-based (Meta matches its electricity with renewable purchases)."),
)


# --- Safety enforcement sources ---
SICK_NANOSCAN3_CORE = _ds(
    "prov:sick-nanoscan3-nans3-caaz30aa1",
    "SICK nanoScan3 Core safety laser scanner, NANS3-CAAZ30AA1, product data sheet (2024-12-17)",
    "https://www.sick.com/us/en/catalog/products/safety/safety-laser-scanners/nanoscan3/c/g464152",
    verified="2026-10-20",
    notes=(
        "Protective field range 3 m, warning field range 10 m, response time 85 ms, protective "
        "field supplement 65 mm, SIL 2 (IEC 61508), PL d (EN ISO 13849), Type 3, scan angle "
        "275 deg. Transcribed from the lecture deck's datasheet excerpt; scan angle from the "
        "product family page; not re-read against the PDF in this pass."
    ),
)

# --- Agent evaluation results ---




# Fitting a training step on one accelerator
ACCELERATOR_ONCHIP_SRAM_RANGE = _est(
    "prov:accelerator-onchip-sram-range",
    "Modern datacenter GPU on-chip SRAM capacity and bandwidth envelope (NVIDIA H100 Architecture Whitepaper; Dao et al., 2022)",
    ("Representative range for one datacenter accelerator chip's on-chip SRAM (registers, shared memory, L1 and "
     "L2 together): 30 to 50 MB at roughly 15 to 20 TB/s. The H100 has 50 MiB of L2 and 228 KiB of shared "
     "memory per SM across 132 SMs; Dao et al. (2022) report the A100's SRAM as 20 MB at 19 TB/s."),
    verified="2026-10-20",
)

# --- Model compression results (Literature.CompressionResults) ---

# --- Hardware acceleration: TPU energy update and H100 latency measurements ---
JOUPPI_TPUV4I_ISCA_2021 = _lit(
    "prov:jouppi-tpuv4i-isca-2021",
    "Jouppi et al. (2021), Ten Lessons From Three Generations Shaped Google's TPUv4i, ISCA 2021",
    url="https://doi.org/10.1109/ISCA52012.2021.00010",
    verified="2026-10-20",
    notes=("Table 2 updates Horowitz's 45 nm energy table to 7 nm: FP32 multiply 3.7 -> 1.31 pJ; "
           "memory per 64-bit access, DDR3/4 DRAM (I/O only) 1,300 pJ at both nodes."),
)

# --- Shared-hardware interference and placement evidence ---
# Values as read from each source at the location named in the notes; the
# section and figure locations follow the citations already carried by the
# course material that quotes them.

# --- Mapping a computation onto an accelerator ---

# --- Quantization ---

# --- Supervisory intervention: takeover studies, regulations, embedded crypto ---

# --- Fault injection and attacks on robot proposers ---

# --- Model serving on one machine ---

# --- Reinforcement learning from verifiable rewards ---


# --- Responsible physical AI: penalties, per-group detection ---

# --- ML operations, part 1: Zillow Offers, ML outages, change-driven outages ---

# --- Benchmarking, deciding from measurements ---

# --- Serving a stream of tokens ---

# --- Engineering Physical AI: premises no sensor reports ---
SICK_DETEC4_SET_30_450 = _ds(
    "prov:sick-detec4-set-30-450",
    "SICK AG, deTec4 Set 30/450 safety light curtain, product data sheet (part no. 1103376, 2024-11-26)",
    "https://www.motionworld.com/assets/SICK-deTec4_Set_30_450-Datasheet.pdf",
    verified="2026-10-20",
    notes=("Read 2026-10-20: resolution 30 mm, protective field height 450 mm, scanning range 30 m; response "
           "time 10 ms (uncoded), 14 ms (code 1 or code 2); Type 4 (IEC 61496-1); SIL 3 (IEC 61508); "
           "Category 4 and PL e (ISO 13849-1); PFHD single device 15.3 x 10^-9, cascade with one guest "
           "30.5 x 10^-9. The set ships deTec4 Prime parts (C4P-EA04531C00, C4P-SA04531A00)."),
)




# --- ML operations, part 2: monitoring, alerting, retraining ---

# --- Responsible engineering: carbon accounting and duties ---

# --- Course-overview anchors: BLOOM's published run files, Alps, ChatGPT traffic ---

# --- Evaluation sets: task and question counts ---
SWE_BENCH_VERIFIED = _lit(
    "prov:openai-swe-bench-verified-2024",
    "OpenAI (2024), Introducing SWE-bench Verified",
    url="https://openai.com/index/introducing-swe-bench-verified/",
    verified="2026-12-27",
    notes="'a subset of the original test set from SWE-bench, consisting of 500 samples verified to be non-problematic by our human annotators.'",
)
SWE_BENCH_LITE = _lit(
    "prov:swe-bench-lite-2024",
    "Jimenez, Yang, and Geng (2024), SWE-bench Lite",
    url="https://www.swebench.com/lite.html",
    verified="2026-12-27",
    notes="'sampled 300 test instances and 23 development instances'. Only the test instances are stored.",
)
HENDRYCKS_MMLU = _lit(
    "prov:hendrycks-mmlu-2021",
    "Hendrycks et al. (2021), Measuring Massive Multitask Language Understanding",
    url="https://arxiv.org/abs/2009.03300",
    verified="2026-12-27",
    notes="57 tasks and 14,079 test questions as the paper states them. The Hugging Face copy cais/mmlu holds 14,042 test rows.",
)
CHEN_HUMANEVAL = _lit(
    "prov:chen-humaneval-2021",
    "Chen et al. (2021), Evaluating Large Language Models Trained on Code",
    url="https://arxiv.org/abs/2107.03374",
    verified="2026-12-27",
    notes="'a set of 164 hand-written programming problems, which we call the HumanEval dataset'.",
)

# --- Course-overview anchors: robot fleets and one mobile manipulator's datasheets ---

# --- Course-overview anchors: chat traffic, tokens per word, a restarted reactor ---
CHATGPT_DAILY_PROMPTS_2025 = _report(
    "prov:openai-axios-chatgpt-prompts-2025",
    "OpenAI to Axios (2025), ChatGPT users send 2.5 billion prompts a day, reported by TechCrunch, 21 July 2025",
    "https://techcrunch.com/2025/07/21/chatgpt-users-send-2-5-billion-prompts-a-day/",
    notes=("'ChatGPT receives 2.5 billion prompts from global users every day, OpenAI told Axios'; about "
           "330 million of them from US users. A company statement, not audited. Read 2026-10-20."),
)
OPENAI_TOKENIZER_GUIDE = _conv(
    "prov:openai-tokenizer-guide",
    "OpenAI, What are tokens and how to count them? (help center) and the Tokenizer page, "
    "https://platform.openai.com/tokenizer",
    notes=("'A helpful rule of thumb is that one token generally corresponds to ~4 characters of text for "
           "common English text. This translates to roughly 3/4 of a word (so 100 tokens ~= 75 words).' "
           "A rule of thumb for English with OpenAI's tokenizers. Read 2026-10-20."),
)
