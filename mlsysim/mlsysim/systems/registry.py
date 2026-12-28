import warnings

from .types import (
    CheckpointStoragePath,
    Fleet,
    NetworkFabric,
    Node,
    NodeStorageConfig,
    PodEnvelope,
    RackProfile,
    StorageSubsystem,
)
from .reliability import Reliability
from .orchestration import Orchestration as OrchestrationProfile
from ..core.units import ureg, Q_, Gbps, GB, GiB, TB, TiB, watt, MB, kilowatt, pJ, bit
from ..core.provenance import sourced, sourced_qty
from ..hardware.registry import Hardware
from ..core.registry import Registry
from ..core.types import Metadata
from ..core import provenance_catalog as pc

# Multi-hop end-to-end cluster fabric one-way transit latencies (leaf-spine-leaf
# switches, optical cabling, and FEC across racks). Distinct from SwitchFabric's
# single-hop adjacent-rank collective-launch anchors (AlphaNdr 1.5 us, AlphaRoce
# 5.0 us), which model one hop inside a leaf/rail domain.
IB_NDR_LATENCY_US = sourced(5, pc.FABRIC_LATENCY_ASSUMPTIONS, name="InfiniBand NDR multi-hop fabric latency (μs)", description="End-to-end multi-hop cluster transit latency for InfiniBand NDR fabrics.")
IB_HDR_LATENCY_US = sourced(7, pc.FABRIC_LATENCY_ASSUMPTIONS, name="InfiniBand HDR multi-hop fabric latency (μs)", description="End-to-end multi-hop cluster transit latency for InfiniBand HDR fabrics.")
ROCE_LATENCY_US = sourced(10, pc.FABRIC_LATENCY_ASSUMPTIONS, name="RoCE multi-hop fabric latency (μs)", description="End-to-end multi-hop cluster transit latency for RoCE v2 fabrics.")
TCP_LATENCY_US = sourced(50, pc.FABRIC_LATENCY_ASSUMPTIONS, name="TCP latency (μs)", description="One-way end-to-end latency for TCP over Ethernet.")

_INFINIBAND_HDR_BW = 200 * Gbps
_INFINIBAND_NDR_BW = 400 * Gbps
_INFINIBAND_XDR_BW = 800 * Gbps
_INFINIBAND_GDR_BW = 1600 * Gbps

_FABRIC_PROV = {
    "hdr": pc.INFINIBAND_HDR_GBS,
    "ndr": pc.INFINIBAND_NDR_GBS,
    "xdr": pc.INFINIBAND_XDR_GBS,
    "eth400": pc.ETHERNET_400G_GBS,
    "eth800": pc.ETHERNET_800G_GBS,
    "eth1p6t": pc.ETHERNET_1P6T_GBS,
    "gdr": pc.INFINIBAND_GDR_GBS,
    "roce": pc.ROCE_100G_GBS,
}


class Nodes(Registry):
    """Vetted reference nodes."""
    DGX_H100 = Node(
        name="DGX H100",
        accelerator=Hardware.Cloud.H100,
        accelerators_per_node=8,
        intra_node_bw=Hardware.Cloud.H100.nvlink.bandwidth_per_direction,
        nics_per_node=8,
        # Power: pc.DGX_H100_USER_GUIDE_POWER -- six 3.3 kW PSUs in
        # 4+2 redundancy, 10.2 kW max. nics_per_node counts the eight compute
        # ConnectX-7 IB cards; the two dual-port storage/in-band Ethernet cards are excluded.
        psus_per_node=6,
        psu_redundancy=2,
        psu_rating=3.3 * kilowatt,
        max_power=10.2 * kilowatt,
        host_memory=2 * TiB,
        host_cpu="Dual Intel Xeon Platinum 8480C",
        host_cpu_cores=112,
        host_memory_bw=614 * (GB / ureg.second),
        # Physical composition: pc.DGX_H100_USER_GUIDE_PHYSICAL
        # -- four NVSwitch chips, 18 NVLink links per GPU, 287.6 lb (130.45 kg).
        nvswitch_count=4,
        nvlink_links_per_accelerator=18,
        mass=130.45 * ureg.kilogram,
        rack_units=8,
        metadata=Metadata(
            provenance=pc.DGX_H100_SYSTEM_SPEC,
            description="Official NVIDIA DGX H100 server: 8x H100 80GB SXM5, Dual Intel Xeon 8480C (112 cores).",
        ),
    )
    HGX_H100_EPYC = Node(
        name="HGX H100 (Dual AMD EPYC 9654)",
        accelerator=Hardware.Cloud.H100,
        accelerators_per_node=8,
        intra_node_bw=Hardware.Cloud.H100.nvlink.bandwidth_per_direction,
        nics_per_node=8,
        host_memory=1.5 * TiB,
        host_cpu="Dual AMD EPYC 9654",
        host_cpu_cores=192,
        host_memory_bw=921.6 * (GB / ureg.second),  # two sockets x 12 channels x DDR5-4800
        metadata=Metadata(
            provenance=pc.HGX_H100_EPYC_SYSTEM_SPEC,
            description="High-density agent evaluation node: 8x H100 SXM5, Dual AMD EPYC 9654 (192 cores).",
        ),
    )
    Workstation_M3Max = Node(
        name="MacBook Pro M3 Max Workstation",
        accelerator=Hardware.Workstation.MacBookM3Max,
        accelerators_per_node=1,
        intra_node_bw=Hardware.Workstation.MacBookM3Max.memory.bandwidth,
        nics_per_node=1,
        host_memory=128 * GiB,
        host_cpu="Apple M3 Max 16-Core",
        host_cpu_cores=16,
        host_memory_bw=Hardware.Workstation.MacBookM3Max.memory.bandwidth,
        metadata=Metadata(
            provenance=pc.APPLE_M3_MAX_WORKSTATION_SPEC,
            description="Apple Silicon unified memory developer baseline (16-core CPU + 40-core GPU).",
        ),
    )
    DGX_A100 = Node(
        name="DGX A100",
        accelerator=Hardware.Cloud.A100,
        accelerators_per_node=8,
        intra_node_bw=Hardware.Cloud.A100.nvlink.bandwidth_per_direction,
        nics_per_node=8,
        # Power: pc.DGX_A100_USER_GUIDE_POWER -- six 3 kW PSUs in
        # 3+3 redundancy, 6.5 kW max.
        psus_per_node=6,
        psu_redundancy=3,
        psu_rating=3.0 * kilowatt,
        max_power=6.5 * kilowatt,
        metadata=Metadata(
            provenance=pc.DGX_A100_USER_GUIDE_POWER,
            description="Official NVIDIA DGX A100 server: 8x A100 80GB SXM4, six 3 kW PSUs in 3+3 redundancy (6.5 kW max).",
        ),
    )
    DGX_B200 = Node(
        name="DGX B200",
        accelerator=Hardware.Cloud.B200,
        accelerators_per_node=8,
        intra_node_bw=Hardware.Cloud.B200.nvlink.bandwidth_per_direction,
        nics_per_node=8,
        # Power: pc.DGX_B200_USER_GUIDE_POWER -- six 3.3 kW PSUs in
        # 5+1 redundancy, 14.3 kW max.
        psus_per_node=6,
        psu_redundancy=1,
        psu_rating=3.3 * kilowatt,
        max_power=14.3 * kilowatt,
        metadata=Metadata(
            provenance=pc.DGX_B200_USER_GUIDE_POWER,
            description="Official NVIDIA DGX B200 server: 8x B200 180GB SXM6, six 3.3 kW PSUs in 5+1 redundancy (14.3 kW max).",
        ),
    )
    Kempner_H100_4GPU = Node(
        name="Kempner H100 4-GPU Server",
        accelerator=Hardware.Cloud.H100,
        accelerators_per_node=4,
        intra_node_bw=Hardware.Cloud.H100.nvlink.bandwidth_per_direction,
        nics_per_node=4,
        metadata=Metadata(
            provenance=pc.KEMPNER_AI_CLUSTER_H100,
            description="Kempner H100 partition server envelope: four H100 80GB GPUs per server.",
        ),
    )
    GrandTeton_H100 = Node(
        name="Meta Grand Teton (8x H100)",
        accelerator=Hardware.Cloud.H100,
        accelerators_per_node=8,
        intra_node_bw=Hardware.Cloud.H100.nvlink.bandwidth_per_direction,
        nics_per_node=8,
        metadata=Metadata(
            provenance=pc.META_GENAI_INFRA_2024,
            description="Meta Grand Teton GPU server: eight H100 GPUs per node.",
        ),
    )
    Server_8x_MI300X = Node(
        name="8x MI300X Server",
        accelerator=Hardware.Cloud.MI300X,
        accelerators_per_node=8,
        # The eight-device baseboard provides seven full-duplex links per
        # accelerator. AMD quotes send plus receive. Node uses injection only.
        # https://www.amd.com/en/products/accelerators/instinct/mi300/platform.html
        intra_node_bw=896 * (GB / ureg.second) / 2,
        nics_per_node=8,
        host_memory=1.5 * TiB,
        max_power=10.0 * kilowatt,
        metadata=Metadata(
            provenance=Hardware.Cloud.MI300X.metadata.provenance,
            description="8x AMD Instinct MI300X OAM server node (1.5 TB HBM3, Infinity Fabric).",
        ),
    )


class _DeprecatedGxdr:
    def __get__(self, instance, owner) -> NetworkFabric:
        warnings.warn(
            "InfiniBand_GXDR is deprecated and will be removed in 0.5.0. Use InfiniBand_GDR instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return owner.InfiniBand_GDR


class Fabrics(Registry):
    """Vetted network fabrics (canonical bandwidth + latency)."""
    __registry_list_exclude__ = frozenset({"InfiniBand_GXDR"})

    Ethernet_10G = NetworkFabric(
        name="10GbE", bandwidth=10 * Gbps, latency=Q_(TCP_LATENCY_US, "us"),
        metadata=Metadata(provenance=pc.FABRIC_LATENCY_ASSUMPTIONS, description="Standard 10 Gb/s Ethernet fabric with TCP latency."),
    )
    Ethernet_100G = NetworkFabric(
        name="100GbE", bandwidth=100 * Gbps, latency=Q_(TCP_LATENCY_US, "us"),
        metadata=Metadata(provenance=pc.FABRIC_LATENCY_ASSUMPTIONS, description="Standard 100 Gb/s Ethernet fabric with TCP latency."),
    )
    Ethernet_400G = NetworkFabric(
        name="400GbE", bandwidth=400 * Gbps, latency=Q_(TCP_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["eth400"], description="High-speed 400 Gb/s Ethernet fabric."),
    )
    Ethernet_800G = NetworkFabric(
        name="800GbE", bandwidth=800 * Gbps, latency=Q_(TCP_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["eth800"], description="High-speed 800 Gb/s Ethernet fabric."),
    )
    Ethernet_1P6T = NetworkFabric(
        name="1.6TbE", bandwidth=1600 * Gbps, latency=Q_(TCP_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["eth1p6t"], description="1.6 Tb/s Ethernet fabric (IEEE 802.3dj)."),
    )
    RoCE_100G = NetworkFabric(
        name="100GbE RoCE", bandwidth=100 * Gbps, latency=Q_(ROCE_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["roce"], description="100 Gb/s RDMA over Converged Ethernet (RoCE v2) fabric."),
    )
    InfiniBand_HDR = NetworkFabric(
        name="IB HDR", bandwidth=_INFINIBAND_HDR_BW, latency=Q_(IB_HDR_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["hdr"], description="200 Gb/s InfiniBand HDR fabric."),
    )
    InfiniBand_NDR = NetworkFabric(
        name="IB NDR", bandwidth=_INFINIBAND_NDR_BW, latency=Q_(IB_NDR_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["ndr"], description="400 Gb/s NVIDIA Quantum-2 InfiniBand NDR fabric."),
    )
    InfiniBand_XDR = NetworkFabric(
        name="IB XDR", bandwidth=_INFINIBAND_XDR_BW, latency=Q_(IB_NDR_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["xdr"], description="800 Gb/s InfiniBand XDR fabric (latency assumed equal to NDR; not specified)."),
    )
    # IBTA names the 1.6 Tb/s generation GDR. InfiniBand_GXDR is its former name here
    # and stays as an alias through 0.4.x.
    InfiniBand_GDR = NetworkFabric(
        name="IB GDR", bandwidth=_INFINIBAND_GDR_BW, latency=Q_(IB_NDR_LATENCY_US, "us"),
        metadata=Metadata(provenance=_FABRIC_PROV["gdr"], description="1.6 Tb/s InfiniBand GDR fabric (IBTA roadmap; latency assumed equal to NDR; not specified)."),
    )
    InfiniBand_GXDR = _DeprecatedGxdr()
    InfiniBand_EDR = NetworkFabric(
        name="IB EDR", bandwidth=100 * Gbps,
        metadata=Metadata(provenance=pc.INFINIBAND_SPEC, description="EDR InfiniBand, 100 Gb/s per port (latency not modeled)."),
    )
    RoCE_400G = NetworkFabric(
        name="400GbE RoCE", bandwidth=400 * Gbps, latency=Q_(ROCE_LATENCY_US, "us"),
        metadata=Metadata(provenance=pc.META_GENAI_INFRA_2024, description="400 Gb/s RoCE v2 fabric (Meta GenAI cluster class)."),
    )
    InfiniBand_NDR_Oversub2to1 = NetworkFabric(
        name="IB NDR (2:1 oversubscribed)", bandwidth=_INFINIBAND_NDR_BW,
        latency=Q_(IB_NDR_LATENCY_US, "us"), oversubscription_ratio=2.0,
        metadata=Metadata(provenance=pc.FABRIC_OVERSUBSCRIPTION_PROFILES, description="400 Gb/s InfiniBand NDR fabric with 2:1 oversubscription."),
    )
    InfiniBand_NDR_Oversub4to1 = NetworkFabric(
        name="IB NDR (4:1 oversubscribed)", bandwidth=_INFINIBAND_NDR_BW,
        latency=Q_(IB_NDR_LATENCY_US, "us"), oversubscription_ratio=4.0,
        metadata=Metadata(provenance=pc.FABRIC_OVERSUBSCRIPTION_PROFILES, description="400 Gb/s InfiniBand NDR fabric with 4:1 oversubscription."),
    )


_TIER_PROV = pc.CLUSTER_TIER_CONVENTIONS


class Clusters(Registry):
    """Reference fleet tiers (256 / 1k / 2k / 8k / 10k / 100k GPUs)."""
    Research_256 = Fleet(
        name="Research Cluster (256 GPUs)",
        node=Nodes.DGX_H100,
        count=32,
        fabric=Fabrics.Ethernet_100G,
        metadata=Metadata(provenance=_TIER_PROV, description="Small cluster tier (256 GPUs)."),
    )
    Lab_64_H100 = Fleet(
        name="Lab Cluster (64 H100 GPUs)",
        node=Nodes.DGX_H100,
        count=8,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Small lab tier (64 H100 GPUs)."),
    )
    Training_512_H100 = Fleet(
        name="Training Cluster (512 H100 GPUs)",
        node=Nodes.DGX_H100,
        count=64,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Mid-small training tier (512 H100 GPUs)."),
    )
    Production_2K = Fleet(
        name="Production Cluster (2048 GPUs)",
        node=Nodes.DGX_H100,
        count=256,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Medium cluster tier (2048 GPUs)."),
    )
    Training_1K = Fleet(
        name="Training Cluster (1024 GPUs)",
        node=Nodes.DGX_H100,
        count=128,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Mid cluster tier (1024 GPUs)."),
    )
    # The 1,024- and 2,048-GPU variants use NDR InfiniBand.
    # Training_1K and Production_2K use HDR.
    Training_1K_NDR = Fleet(
        name="Training Cluster (1024 GPUs, NDR InfiniBand)",
        node=Nodes.DGX_H100,
        count=128,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Mid cluster tier (1024 GPUs) on NDR InfiniBand."),
    )
    Production_2K_NDR = Fleet(
        name="Production Cluster (2048 GPUs, NDR InfiniBand)",
        node=Nodes.DGX_H100,
        count=256,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Medium cluster tier (2048 GPUs) on NDR InfiniBand."),
    )
    Training_1K_A100 = Fleet(
        name="Training Cluster (1024 A100 GPUs)",
        node=Nodes.DGX_A100,
        count=128,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(
            provenance=_TIER_PROV,
            description="A100/HDR mid cluster tier (1024 GPUs).",
        ),
    )
    Frontier_8K = Fleet(
        name="Frontier Cluster (8192 GPUs)",
        node=Nodes.DGX_H100,
        count=1024,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Large cluster tier (8192 GPUs)."),
    )
    Training_10K = Fleet(
        name="Training Cluster (10000 GPUs)",
        node=Nodes.DGX_H100,
        count=1250,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Large training tier (10000 GPUs)."),
    )
    Reference_25K_H100 = Fleet(
        name="Reference H100 Cluster (25000 GPUs)",
        node=Nodes.DGX_H100,
        count=3125,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(
            provenance=_TIER_PROV,
            description="Round-number reference H100 fleet tier (25000 GPUs).",
        ),
    )
    Kempner_H100_384 = Fleet(
        name="Kempner AI Cluster H100 Partition (384 H100 GPUs)",
        node=Nodes.Kempner_H100_4GPU,
        count=96,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(
            provenance=pc.KEMPNER_AI_CLUSTER_H100,
            description="Published Kempner Institute H100 partition before the 2026 heterogeneous expansion.",
        ),
    )
    Mega_100K = Fleet(
        name="Mega Cluster (100000 GPUs)",
        node=Nodes.DGX_H100,
        count=12500,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Mega cluster tier (100k GPUs)."),
    )
    Lab_64_A100 = Fleet(
        name="Lab Cluster (64 A100 GPUs)",
        node=Nodes.DGX_A100,
        count=8,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(provenance=_TIER_PROV, description="Small lab tier (64 A100 GPUs)."),
    )
    DgxH100SuperPodSU = Fleet(
        name="DGX SuperPOD scalable unit (32 DGX H100)",
        node=Nodes.DGX_H100,
        count=32,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(
            provenance=pc.NVIDIA_DGX_SUPERPOD_H100_RA,
            description="One DGX SuperPOD scalable unit: 32 DGX H100 nodes (256 GPUs) on NDR InfiniBand.",
        ),
    )
    Meta_RSC_A100_16K = Fleet(
        name="Meta AI Research SuperCluster (16,000 A100)",
        node=Nodes.DGX_A100,
        count=2000,
        fabric=Fabrics.InfiniBand_HDR,
        metadata=Metadata(
            provenance=pc.META_RSC_2022,
            description="Meta RSC full build-out: 2,000 DGX A100 nodes (16,000 GPUs) on 200 Gb/s InfiniBand.",
        ),
    )
    Meta_GenAI_H100_24K_RoCE = Fleet(
        name="Meta GenAI cluster (24,576 H100, RoCE)",
        node=Nodes.GrandTeton_H100,
        count=3072,
        fabric=Fabrics.RoCE_400G,
        metadata=Metadata(
            provenance=pc.META_GENAI_INFRA_2024,
            description="Meta 24K-GPU GenAI cluster on a 400 Gb/s RoCE fabric.",
        ),
    )
    Meta_GenAI_H100_24K_IB = Fleet(
        name="Meta GenAI cluster (24,576 H100, InfiniBand)",
        node=Nodes.GrandTeton_H100,
        count=3072,
        fabric=Fabrics.InfiniBand_NDR,
        metadata=Metadata(
            provenance=pc.META_GENAI_INFRA_2024,
            description="Meta 24K-GPU GenAI cluster on NVIDIA Quantum-2 400 Gb/s InfiniBand.",
        ),
    )
    Training_1K_B200 = Fleet(
        name="Training Cluster (1024 B200 GPUs)",
        node=Nodes.DGX_B200,
        count=128,
        fabric=Fabrics.InfiniBand_XDR,
        metadata=Metadata(
            provenance=_TIER_PROV,
            description="B200/XDR mid-cluster training tier (1024 GPUs).",
        ),
    )
    Meta_Llama3_16K_H100 = Fleet(
        name="Meta Llama 3 cluster (16,384 H100)",
        node=Nodes.DGX_H100,
        count=2048,
        # Dubey et al. (2024), Sec. 3.3.1: the 405B model trained on RoCE; InfiniBand
        # carried the smaller models. DGX_H100 stands in for Meta's Grand Teton server.
        fabric=Fabrics.RoCE_400G,
        metadata=Metadata(
            provenance=pc.DUBEY_LLAMA3_2024,
            description="Meta 16K-GPU Llama 3 405B training cluster on 400 Gb/s RoCE. DGX H100 nodes stand in for Grand Teton servers, and the 1:7 oversubscription of the top switch layer is not modeled.",
        ),
    )


class Pods(Registry):
    """Reference accelerator pod envelopes (not K8s runtime)."""
    # Chips and memory are from Jouppi et al. (2023), Table 4 (4,096 chips, 32 GiB
    # each). The 3 MW power is an MLSysIM estimate with no published source and no
    # recorded boundary: the chips alone draw about 0.79 MW at the paper's measured
    # 192 W maximum, so it is not on the chips-only boundary of TPUv5p_8960 below.
    TPUv4_4096 = PodEnvelope(
        name="Cloud TPU v4 Pod (4096 chips)",
        chips=4096,
        memory=128 * TiB,
        power=3 * ureg.megawatt,
        chips_per_cube=64,
        metadata=Metadata(
            provenance=pc.TPU_V4_POD_ENVELOPE,
            description="TPU v4 pod: 4,096 chips and 128 TiB of HBM from the paper; 3 MW is an MLSysIM power estimate, about 3.8 times the chips-only draw, not a published figure.",
        ),
    )
    # Chips-only envelope: memory and power are the per-chip
    # registry values times 8,960 (no host, network, or cooling overhead).
    TPUv5p_8960 = PodEnvelope(
        name="Cloud TPU v5p Pod (8960 chips)",
        chips=8960,
        memory=8960 * Hardware.Cloud.TPUv5p.memory.capacity,
        power=8960 * Hardware.Cloud.TPUv5p.tdp,
        metadata=Metadata(
            provenance=pc.GOOGLE_TPU_V5P,
            description="Full TPU v5p pod: 8,960 chips; memory and power are chips-only sums of per-chip registry values.",
        ),
    )


class Racks(Registry):
    """Reusable physical rack profiles."""

    DGX_H100_4Node = RackProfile(
        name="DGX H100 4-node rack",
        node=Nodes.DGX_H100,
        nodes_per_rack=4,
        non_accelerator_power=24.6 * kilowatt,
        # Breakdown of the 24.6 kW non-accelerator budget in pc.DGX_H100_RACK_REFERENCE.
        # IT components sum to 18.4 kW, matching 4 x 10.2 kW = 40.8 kW DGX H100 nameplate
        # IT max (22.4 kW GPUs + 18.4 kW host/NVSwitch/NIC/conversion = 40.8 kW IT).
        # Adding 6.2 kW facility cooling gives 47.0 kW total (implied PUE 1.152 >= 1.12).
        host_power=9.6 * kilowatt,
        switch_power=3.2 * kilowatt,
        network_power=1.6 * kilowatt,
        conversion_loss_power=4.0 * kilowatt,
        cooling_allocation_power=6.2 * kilowatt,
        metadata=Metadata(
            provenance=pc.DGX_H100_RACK_REFERENCE,
            description="Reference 32-H100 rack profile matching four DGX H100 nodes at the 10.2 kW datasheet IT maximum (40.8 kW IT: 22.4 kW GPUs + 9.6 kW host + 3.2 kW NVSwitch + 1.6 kW networking + 4.0 kW conversion) plus 6.2 kW cooling overhead (47.0 kW total, implied PUE 1.152).",
        ),
    )



class SwitchFabric(Registry):
    """Switch-ASIC capacity, 400G optics power, and α-β / FEC / hop latency reference
    figures for datacenter network-fabric and interconnect models."""

    NdrSwitchPorts = sourced(64, pc.NVIDIA_QUANTUM2_QM97XX_SWITCH,
        name="NDR switch ports", description="Reference 64-port NDR switch used for two-tier fabric sizing.")
    NdrLeafDownlinkPorts = sourced(32, pc.NDR_LEAF_SPINE_64_PORT_SPLIT,
        name="NDR leaf downlink ports", description="Reference downlinks per 64-port leaf switch.")
    NdrLeafUplinkPorts = sourced(32, pc.NDR_LEAF_SPINE_64_PORT_SPLIT,
        name="NDR leaf uplink ports", description="Reference uplinks per 64-port leaf switch.")
    SwitchAsic51T2 = sourced_qty(51_200 * Gbps, pc.SWITCH_OPTICS_REFERENCE,
        name="Switch ASIC 51.2T", description="Single-ASIC switch capacity (51.2 Tb/s class).")
    SwitchAsic102T4 = sourced_qty(102_400 * Gbps, pc.SWITCH_OPTICS_REFERENCE,
        name="Switch ASIC 102.4T", description="Single-ASIC switch capacity (102.4 Tb/s class).")
    OpticsPluggable400G = sourced_qty(10 * watt, pc.SWITCH_OPTICS_REFERENCE,
        name="400G pluggable optics power", description="Power of one 400G pluggable transceiver; a link has one at each end.")
    OpticsCpo400G = sourced_qty(10 * watt, pc.SWITCH_OPTICS_REFERENCE,
        name="400G co-packaged optics power", description="Per-port power for 400G co-packaged optics.")
    # Single-hop adjacent-rank collective-launch α anchors for the ring-allreduce
    # model (RDMA NIC + single leaf hop + communication library launch). Distinct
    # from Fabrics.InfiniBand_NDR.latency (5 µs) and Fabrics.RoCE_100G.latency
    # (10 µs), which represent multi-hop end-to-end cluster fabric transit.
    AlphaNdr = sourced_qty(1.5 * ureg.microsecond, pc.FABRIC_LATENCY_ASSUMPTIONS,
        name="α (NDR base latency)", description="Per-message base latency for the NDR α-β model.")
    AlphaRoce = sourced_qty(5.0 * ureg.microsecond, pc.FABRIC_LATENCY_ASSUMPTIONS,
        name="α (RoCE base latency)", description="Per-message base latency for the RoCE α-β model.")
    # Effective collective-launch α ranges (software stack included), one Low/High pair per
    # interconnect. The single source for every α range table; AlphaNdr and AlphaRoce above
    # are the point anchors and must sit inside the NDR and RoCE ranges (tested).
    EffectiveAlphaNvlinkLow = sourced_qty(1 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (NVLink, low)", description="Low end of the effective per-message collective-launch latency over NVLink.")
    EffectiveAlphaNvlinkHigh = sourced_qty(2 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (NVLink, high)", description="High end of the effective per-message collective-launch latency over NVLink.")
    EffectiveAlphaPcieGen5Low = sourced_qty(2 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (PCIe Gen5, low)", description="Low end of the effective per-message collective-launch latency over PCIe Gen5.")
    EffectiveAlphaPcieGen5High = sourced_qty(5 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (PCIe Gen5, high)", description="High end of the effective per-message collective-launch latency over PCIe Gen5.")
    EffectiveAlphaNdrLow = sourced_qty(1 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (InfiniBand NDR, low)", description="Low end of the effective per-message collective-launch latency over InfiniBand NDR.")
    EffectiveAlphaNdrHigh = sourced_qty(3 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (InfiniBand NDR, high)", description="High end of the effective per-message collective-launch latency over InfiniBand NDR.")
    EffectiveAlphaHdrLow = sourced_qty(2 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (InfiniBand HDR, low)", description="Low end of the effective per-message collective-launch latency over InfiniBand HDR.")
    EffectiveAlphaHdrHigh = sourced_qty(5 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (InfiniBand HDR, high)", description="High end of the effective per-message collective-launch latency over InfiniBand HDR.")
    EffectiveAlphaRoceLow = sourced_qty(5 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (100G RoCE, low)", description="Low end of the effective per-message collective-launch latency over 100G RoCE.")
    EffectiveAlphaRoceHigh = sourced_qty(10 * ureg.microsecond, pc.EFFECTIVE_COLLECTIVE_ALPHA_RANGES,
        name="Effective α (100G RoCE, high)", description="High end of the effective per-message collective-launch latency over 100G RoCE.")
    HopLatency = sourced_qty(0.6 * ureg.microsecond, pc.FABRIC_LATENCY_ASSUMPTIONS,
        name="Per-hop switch latency", description="Approximate per-hop store-and-forward switch latency.")
    FecLatencyLow = sourced_qty(100 * ureg.nanosecond, pc.FABRIC_LATENCY_ASSUMPTIONS,
        name="FEC latency (low)", description="Lower-bound forward-error-correction added latency.")
    FecLatencyHigh = sourced_qty(200 * ureg.nanosecond, pc.FABRIC_LATENCY_ASSUMPTIONS,
        name="FEC latency (high)", description="Upper-bound forward-error-correction added latency.")


class NetworkEnergy(Registry):
    """Network data-transfer energy anchors (order-of-magnitude intuition)."""

    Per5gMb = sourced_qty(100 * ureg.millijoule / MB, pc.NETWORK_ENERGY_ANCHORS,
        name="5G transfer energy per MB", description="Approximate radio-access energy to move 1 MB over 5G.")
    # Hardware.Tech.Movement.Network specifies 10,000 pJ/byte for datacenter networks.
    NvlinkEnergyPerBit = sourced_qty(7.5 * pJ / bit, pc.NETWORK_ENERGY_ANCHORS,
        name="NVLink energy per bit", description="Representative midpoint of a 5--10 pJ/bit NVLink transfer envelope.")
    InfiniBandEnergyPerBit = sourced_qty(35 * pJ / bit, pc.NETWORK_ENERGY_ANCHORS,
        name="InfiniBand energy per bit", description="Representative midpoint of a 20--50 pJ/bit switched-network transfer envelope.")
    # Short-range radio transmit envelope for the edge-versus-radio comparison.
    RadioBitLow = sourced_qty(100_000 * pJ / bit, pc.NETWORK_ENERGY_ANCHORS,
        name="Short-range radio energy per bit (low)", description="Low end of an order-of-magnitude Bluetooth/Wi-Fi transmit envelope per bit.")
    RadioBitHigh = sourced_qty(500_000 * pJ / bit, pc.NETWORK_ENERGY_ANCHORS,
        name="Short-range radio energy per bit (high)", description="High end of an order-of-magnitude Bluetooth/Wi-Fi transmit envelope per bit.")


class Storage(Registry):
    """Reusable storage-system profiles for data and checkpoint paths."""

    TraditionalGpuIoLatency = sourced_qty(
        120 * ureg.microsecond,
        pc.STORAGE_ACCESS_PATH_REFERENCE,
        name="Traditional GPU storage path latency",
        description="Reference per-transfer latency for CPU-mediated storage-to-GPU I/O.",
    )
    GpuDirectStorageLatency = sourced_qty(
        30 * ureg.microsecond,
        pc.STORAGE_ACCESS_PATH_REFERENCE,
        name="GPU Direct Storage path latency",
        description="Reference per-transfer latency for GPU Direct Storage bypass I/O.",
    )

    LocalNvmeGen5 = StorageSubsystem(
        name="Local NVMe SSD (Gen5)",
        storage_tech=Hardware.Tech.Storage.NvmeGen5,
        bandwidth=Hardware.Tech.Storage.NvmeGen5.bandwidth,
        latency=Q_(10.0, "us"),
        iops=1_500_000,
        media="NVMe SSD",
        interface="PCIe Gen5",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Enterprise PCIe Gen5 local NVMe SSD storage subsystem.",
        ),
    )
    LocalNvmeGen4 = StorageSubsystem(
        name="Local NVMe SSD (Gen4)",
        storage_tech=Hardware.Tech.Storage.NvmeGen4,
        bandwidth=Hardware.Tech.Storage.NvmeGen4.bandwidth,
        latency=Hardware.Tech.Storage.NvmeGen4.latency,
        media="NVMe SSD",
        interface="PCIe Gen4",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Enterprise PCIe Gen4 local NVMe SSD storage subsystem.",
        ),
    )
    LocalNvmeGen3 = StorageSubsystem(
        name="Local NVMe SSD (Gen3)",
        storage_tech=Hardware.Tech.Storage.NvmeGen3,
        bandwidth=Hardware.Tech.Storage.NvmeGen3.bandwidth,
        iops=500_000,
        media="NVMe SSD",
        interface="PCIe Gen3",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Enterprise PCIe Gen3 local NVMe SSD storage subsystem.",
        ),
    )
    SataSsd = StorageSubsystem(
        name="SATA SSD",
        bandwidth=550 * (MB / ureg.second),
        iops=10_000,
        media="SATA SSD",
        interface="SATA",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Standard SATA III 6 Gb/s solid-state drive storage subsystem.",
        ),
    )
    SataSsdEffective = StorageSubsystem(
        name="SATA SSD (effective sequential)",
        bandwidth=500 * (MB / ureg.second),
        media="SATA SSD",
        interface="SATA",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Effective sequential bandwidth profile for SATA SSD storage.",
        ),
    )
    Hdd7200Rpm = StorageSubsystem(
        name="7.2k RPM HDD",
        bandwidth=150 * (MB / ureg.second),
        iops=100,
        media="HDD",
        interface="SATA",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Enterprise 7,200 RPM mechanical hard disk drive storage subsystem.",
        ),
    )
    CloudBlockStorageBaseline = StorageSubsystem(
        name="Cloud block storage baseline",
        bandwidth=250 * (MB / ureg.second),
        media="cloud block volume",
        durability="durable",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Baseline high-performance cloud network block storage volume.",
        ),
    )
    ObjectStoreSingleStream = StorageSubsystem(
        name="Object storage single-stream read",
        bandwidth=100 * (MB / ureg.second),
        media="object storage",
        interface="HTTP range request",
        durability="durable",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Single-stream cloud object store read performance profile.",
        ),
    )
    LocalNvmeTrainingLow = StorageSubsystem(
        name="Local NVMe training tier (low)",
        bandwidth=3 * (GB / ureg.second),
        media="NVMe SSD",
        interface="PCIe",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Lower-tier local NVMe training scratch storage subsystem.",
        ),
    )
    LocalNvmeTrainingTypical = StorageSubsystem(
        name="Local NVMe training tier (typical)",
        bandwidth=5 * (GB / ureg.second),
        media="NVMe SSD",
        interface="PCIe",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Typical-tier local NVMe training scratch storage subsystem.",
        ),
    )
    LocalNvmeGen4x4 = NodeStorageConfig(
        name="4x local Gen4 NVMe drives per node",
        device=LocalNvmeGen4,
        devices_per_node=4,
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="4x local enterprise PCIe Gen4 NVMe SSDs in RAID 0 per node.",
        ),
    )
    LocalNvmeGen5x4 = NodeStorageConfig(
        name="4x local Gen5 NVMe drives per node",
        device=LocalNvmeGen5,
        devices_per_node=4,
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="4x local enterprise PCIe Gen5 NVMe SSDs in RAID 0 per node.",
        ),
    )
    LocalNvmeGen4_7T68 = StorageSubsystem(
        name="Local NVMe SSD (Gen4, 7.68 TB)",
        storage_tech=Hardware.Tech.Storage.NvmeGen4,
        capacity=7.68 * TB,
        bandwidth=Hardware.Tech.Storage.NvmeGen4.bandwidth,
        latency=Hardware.Tech.Storage.NvmeGen4.latency,
        media="NVMe SSD",
        interface="PCIe Gen4",
        durability="local",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Enterprise U.2 Gen4 NVMe drive at the common 7.68 TB capacity point.",
        ),
    )
    LocalNvmeGen4_7T68x4 = NodeStorageConfig(
        name="4x local Gen4 7.68 TB NVMe drives per node",
        device=LocalNvmeGen4_7T68,
        devices_per_node=4,
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="4x local enterprise PCIe Gen4 7.68 TB NVMe SSDs per node.",
        ),
    )
    PfsPerNodeShare = StorageSubsystem(
        name="Parallel file system per-client share (uncontended)",
        bandwidth=4 * (GB / ureg.second),
        media="parallel file system",
        durability="durable",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Teaching assumption: uncontended per-client PFS read bandwidth.",
        ),
    )
    PfsOneTbPerSecond = StorageSubsystem(
        name="Reference parallel file system (1 TB/s)",
        bandwidth=1 * (TB / ureg.second),
        media="parallel file system",
        durability="durable",
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Reference aggregate PFS bandwidth for checkpoint-staging examples.",
        ),
    )
    Production2KCheckpointPath = CheckpointStoragePath(
        name="Production 2K checkpoint path",
        local_stage=LocalNvmeGen4x4,
        durable_store=PfsOneTbPerSecond,
        write_bandwidth=PfsOneTbPerSecond.bandwidth,
        metadata=Metadata(
            provenance=pc.STORAGE_TIER_CONVENTIONS,
            description="Reference local-NVMe-to-PFS checkpoint path for a 2K H100 fleet.",
        ),
    )


class Systems(Registry):
    """Registry namespace for Systems."""
    Nodes = Nodes
    Clusters = Clusters
    Fabrics = Fabrics
    Storage = Storage
    SwitchFabric = SwitchFabric
    NetworkEnergy = NetworkEnergy
    Pods = Pods
    Racks = Racks
    Reliability = Reliability
    Orchestration = OrchestrationProfile(
        metadata=Metadata(
            provenance=pc.ORCHESTRATION_ASSUMPTIONS,
            description="Reference Kubernetes and SLURM orchestration overhead and scheduling latency assumptions.",
        )
    )
