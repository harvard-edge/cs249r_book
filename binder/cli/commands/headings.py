"""
``binder headings`` — Heading-case enforcement for MIT Press style.

Enforces the H1/H2 headline-case + H3+ sentence-case policy documented in
the project prose style guide §10.3.1. Preserves ten documented exceptions:
acronyms, hyphenated-acronym compounds, digit-letter models (70B, 3D),
single-letter labels (Archetype A, N-models, S-curve), slash acronyms
(I/O, A/B, M/G/c/K), CamelCase product names (ResNet, FlashAttention),
lowercase-first API names (torch.compile, nn.Module), math spans
($B$, $\\alpha$-$\\beta$), named laws (Amdahl's Law, Young-Daly law),
and legislation (EU AI Act). Compound proper nouns (MLPerf Inference,
Oura Ring, Tensor Cores) are preserved phrase-level.

Subcommands:
    check    — Validate headings; exit 1 on any violation.
    dry-run  — Preview what apply would change across the whole book.
    apply    — Rewrite headings in place to sentence-case compliance.

This module owns the full implementation — no subprocess, no external
script. Invoked from:
    - ``./binder/binder headings {check,dry-run,apply}`` (CLI)
    - ``validate.py:_run_heading_case`` (imports ``find_violations``
      and emits ``ValidationIssue`` objects for the rich check table)
    - Pre-commit: ``./binder/binder check headers`` (includes ``ids`` + ``case`` scopes)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

try:
    from ..core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
    from ..core.qmd import iter_qmd_files
except ImportError:
    try:
        from core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
        from core.qmd import iter_qmd_files
    except ImportError:
        from binder.cli.core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
        from binder.cli.core.qmd import iter_qmd_files

console = Console()


# ─── Rule data ───────────────────────────────────────────────────────────────

def _load_rules() -> Tuple[set[str], set[Tuple[str, str]], set[str], set[str], set[str], set[str], set[str]]:
    """Load heading and callout title case rules from books/config/binder/rules/heading_rules.yaml with static fallback."""
    try:
        from ..core.project_config import default_repo_root, resolve_rule_path
    except ImportError:
        try:
            from core.project_config import default_repo_root, resolve_rule_path
        except ImportError:
            from binder.cli.core.project_config import default_repo_root, resolve_rule_path
    yaml_path = resolve_rule_path(default_repo_root(), "heading_rules.yaml")
    if yaml_path.exists():
        try:
            import yaml
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            acronyms = set(data.get("acronyms_and_proper_nouns", []))
            compound_names = {tuple(p) for p in data.get("compound_names", [])}
            dam_axes = set(data.get("dam_axes", []))
            concept_terms_lower = set(data.get("concept_terms_lower", []))
            skip_headings = set(data.get("skip_headings", []))
            skip_callout_titles = set(data.get("skip_callout_titles", []))
            skip_titles = set(data.get("skip_titles", []))
            if acronyms:
                return (
                    acronyms,
                    compound_names,
                    dam_axes,
                    concept_terms_lower,
                    skip_headings,
                    skip_callout_titles,
                    skip_titles,
                )
        except Exception as exc:
            print(f"binder headings: could not load {yaml_path} ({type(exc).__name__}: {exc}); "
                  "using the built-in fallback rules, which may be out of date", file=sys.stderr)

    # Fallback if YAML is missing
    fallback_acronyms = set("""
    AI ML AIOps MLOps DevOps ClinAIOps MLSys
    GPU GPUs CPU CPUs TPU TPUs NPU DSP ASIC FPGA SoC MCU HBM DRAM SRAM ROM EPROM NVRAM VRAM
    NVMe PCIe PCI NVLink NVSwitch GPUDirect DMA MMIO RDMA CUDA ROCm OpenCL OpenMP MPI NCCL RCCL OpenACC
    CNN CNNs RNN RNNs LSTM GRU MLP MLPs NN DNN LLM LLMs BLAS cuBLAS cuDNN GEMM MAC MACs SIMD SIMT VLIW RISC CISC BatchNorm LayerNorm GroupNorm ReLU GELU SiLU PReLU LeakyReLU Sigmoid Softmax Tanh
    FLOPs FLOP TFLOPs PFLOPs FLOPS TFLOPS PFLOPS TOPS IOPS MIPS FP32 FP16 FP8 FP4 BF16 INT8 INT4 TF32 FP64
    GB TB KB MB PB EB GiB TiB KiB MiB Gbps Mbps Tbps ns μs ms kHz MHz GHz THz Hz Wh kWh MWh W kW MW
    IO OS RTOS VM JVM JIT AOT RPC REST RESTful HTTP HTTPS TCP UDP IP DNS CDN TLS SSL SSH gRPC IPC UX UI
    API APIs SDK CLI IDE GUI SLA SLAs SLI SLO SLOs RAID SSD HDD EEPROM SRE QA KPI
    US UK EU USA FAA FDA IRB NHTSA DARPA NSF NIH IEEE ACM OSDI NSDI NeurIPS ICML ICLR CVPR ECCV ICCV ACL EMNLP NAACL KDD SIGMOD SIGCOMM SOSP FAST ATC HotOS MICRO ISCA HPCA SC
    ImageNet BERT GPT PaLM T5 BART ViT CLIP ResNet AlexNet GoogLeNet MobileNet MobileNets EfficientNet VGG Inception YOLO DLRM BLOOM Gemini Claude Mistral Qwen Kaplan Chinchilla LLaMA Llama
    PyTorch TensorFlow JAX Triton NumPy SciPy Pandas XGBoost ONNX TensorRT TVM MLIR LLVM MLflow OpenAI DeepMind Horovod DeepSpeed Megatron ZeRO FSDP DDP vLLM SGLang Michelangelo FBLearner Vertex Kubeflow Sagemaker
    AllReduce AllGather ReduceScatter AllToAll Broadcast Scatter Gather FlashAttention PagedAttention RoPE ALiBi MoE KV
    MLPerf MLCommons LAPACK LINPACK D·A·M DAM C³ C^3 CCC C3
    TinyML AutoML AutoAugment RandAugment NAS
    NVIDIA AMD Intel ARM Apple Google Amazon Microsoft Meta Facebook IBM Qualcomm TSMC Samsung Uber Tesla DeepSeek Anthropic Cerebras Groq Graphcore SambaNova Tenstorrent Oura Jeep Cherokee Rényi Teton Slurm
    MIT Stanford Berkeley CMU UIUC EPFL ETH Caltech Harvard Princeton Yale Columbia
    Hennessy Patterson Amdahl Gustafson Turing Sutton Karpathy Kuhn Goodhart Horowitz Williams Waterman Knuth Tanenbaum Dean Chintala Huang LeCun Han Reddi Stoica Huyen Emer Kullback Leibler Kolmogorov Smirnov Shannon Bayes Markov Bellman Boltzmann Poisson Taylor Young Daly
    HIPAA GDPR COPPA CCPA FERPA SOX HITRUST ISO SOC NAND NOR SLC MLC TLC QLC NaN Inf
    HBM2 HBM3 HBM3e DDR4 DDR5 GDDR5 GDDR6 GDDR6X LPDDR4 LPDDR5
    V100 A100 H100 H200 B100 B200 GB200 T4 L4 L40 RTX Xeon Epyc Ryzen M1 M2 M3 M4 Grace Hopper Blackwell Ampere Volta Pascal
    TPUv1 TPUv2 TPUv3 TPUv4 TPUv5 TPUv5e TPUv5p
    I II III IV V VI VII VIII IX X XI XII
    Roofline Instinct Xavier Orin Jetson
    Young-Daly Bayes
    Adam AdamW SGD SGDM Adagrad RMSprop Lion Lamb Shampoo Muon
    Clos Fat-Tree Dragonfly Torus Mesh Hypercube Butterfly Go-Back-N
    """.split())

    fallback_compounds = {
        ("MLPerf", "Inference"), ("MLPerf", "Training"), ("MLPerf", "Tiny"),
        ("MLPerf", "Mobile"), ("MLPerf", "Client"), ("MLPerf", "HPC"),
        ("Oura", "Ring"), ("Apple", "Watch"), ("Apple", "Silicon"), ("Google", "Glass"),
        ("Tensor", "Core"), ("Tensor", "Cores"),
        ("EU", "Act"), ("AI", "Act"),
        ("Grand", "Teton"), ("Jeep", "Cherokee"), ("Meta", "Grand"),
        ("FBLearner", "Flow"), ("Vertex", "AI"), ("Amazon", "SageMaker"),
    }
    fallback_dam = {"Data", "Algorithm", "Machine", "Compute", "Computation", "Communication", "Coordination"}
    fallback_concept = {
        "iron law", "degradation equation", "verification gap", "bitter lesson",
        "ml node", "data wall", "compute wall", "memory wall", "power wall",
        "energy corollary", "machine learning operations", "transformer",
        "four pillars framework", "scaling laws", "information roofline",
        "long tail", "data gravity", "napkin math", "starving accelerator",
        "latency cliff", "roofline model",
    }
    fallback_skip = {
        "1-bit Adam: Compression-aware optimization",
        "Empirical validation: 50-layer comparison",
    }
    fallback_callout: set[str] = set()
    fallback_titles: set[str] = set()
    return (
        fallback_acronyms,
        fallback_compounds,
        fallback_dam,
        fallback_concept,
        fallback_skip,
        fallback_callout,
        fallback_titles,
    )

(
    ACRONYMS,
    COMPOUND_NAMES,
    DAM_AXES,
    CONCEPT_TERMS_LOWER,
    SKIP_HEADINGS,
    SKIP_CALLOUT_TITLES,
    SKIP_TITLES,
) = _load_rules()


# ─── Regexes ─────────────────────────────────────────────────────────────────

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)(\s*\{[^}]*\})?\s*$")
TOKEN_RE = re.compile(
    r"""
    (?:[A-Za-z\u0370-\u03ff][A-Za-z0-9\u0370-\u03ff'·³²]*
       (?:[-/\.–][A-Za-z0-9\u0370-\u03ff'·³²]+)*
    )
    | \d+[A-Za-z]*
    | :
    | [^\w\s]
    | \s+
    """,
    re.VERBOSE,
)


# ─── Public API: Violation + find_violations ─────────────────────────────────

@dataclass
class Violation:
    """A single heading-case violation found in a file."""
    path: str
    line: int
    current: str
    expected: str


def find_violations(paths: Iterable[str]) -> List[Violation]:
    """Return all heading-case violations across the given .qmd files.

    Used by ``binder check headers --scope case`` (native, no subprocess)
    and by ``binder headings check``.
    """
    result: List[Violation] = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        if not path.endswith(".qmd"):
            continue
        for line_no, old_line, new_line in _process_file(path, dry_run=True):
            result.append(Violation(
                path=path, line=line_no, current=old_line, expected=new_line,
            ))
    return result


def apply_fixes(paths: Iterable[str]) -> Tuple[int, int]:
    """Apply heading-case fixes in place. Returns (files_changed, total_changes)."""
    files_changed = 0
    total_changes = 0
    for path in paths:
        if not os.path.isfile(path) or not path.endswith(".qmd"):
            continue
        changes = _process_file(path, dry_run=False)
        if changes:
            files_changed += 1
            total_changes += len(changes)
    return files_changed, total_changes


# ─── Internal: tokenization + case classification ────────────────────────────

def _is_single_letter_shape(w: str) -> bool:
    """Return True for a capital-letter label joined to a lowercase word, such as ``S-curve``."""
    return bool(re.match(r"^[A-Z]-[a-z]", w))

def _is_lowercase_api_dotted(w: str) -> bool:
    """Return True for a lowercase dotted API name, such as ``torch.compile`` or ``nn.Module``."""
    return bool(re.match(r"^[a-z][a-z]*\.", w))

def _is_proper_whole(w: str) -> bool:
    """Strict whole-word proper-noun check (no hyphen-splitting heuristics)."""
    if w in ACRONYMS:
        return True
    # Plural: only for multi-letter acronyms (GPUs→GPU) — avoid "Is"→"I"
    if len(w) >= 3 and w.endswith("s") and w[:-1] in ACRONYMS:
        return True
    if len(w) >= 4 and w.endswith("'s") and w[:-2] in ACRONYMS:
        return True
    if _is_single_letter_shape(w):
        return True
    if _is_lowercase_api_dotted(w):
        return True
    if "/" in w and any(c.isupper() for c in w):
        return True
    # Single capital letter label (Archetype A, Case B, variable N)
    if len(w) == 1 and w.isupper() and w.isalpha():
        return True
    # Digit with letter suffix (70B, 3D, 8B)
    if re.match(r"^\d+[A-Z]+$", w):
        return True
    return False

def _is_proper_generic(w: str) -> bool:
    """CamelCase, all-caps, digit-model patterns."""
    if len(w) >= 2 and w.isupper() and w.isalpha():
        return True
    if re.match(r"^[A-Z][a-z]+[A-Z]", w):
        return True
    if re.match(r"^[A-Z][A-Za-z0-9\-]*\d", w):
        return True
    if any(c in w for c in "·") and any(c.isupper() for c in w):
        return True
    return False

def _is_wordlike(tok: str) -> bool:
    """Return True when a token starts with a Latin or Greek letter."""
    return bool(re.match(r"[A-Za-z\u0370-\u03ff]", tok)) and tok != ":"

def _parenthetical_axis(text: str) -> Optional[str]:
    """Return the D\u00b7A\u00b7M axis named in a trailing ``(Axis)`` parenthetical, else None."""
    m = re.search(r"\(([A-Z][a-z]+)\)\s*$", text)
    return m.group(1) if m and m.group(1) in DAM_AXES else None

def _case_hyphenated(w: str, is_start: bool) -> Optional[str]:
    """Apply sentence-case to each part of a hyphenated compound per §10.8."""
    sep = "–" if "–" in w else "-"
    parts = w.split(sep)
    if len(parts) < 2:
        return None
    new_parts: List[str] = []
    for i, p in enumerate(parts):
        if not p:
            new_parts.append(p)
            continue
        preserve = False
        if p in ACRONYMS:
            preserve = True
        elif len(p) >= 3 and p.endswith("s") and p[:-1] in ACRONYMS:
            preserve = True
        elif len(p) >= 2 and p.isupper() and p.isalpha():
            preserve = True
        elif re.match(r"^[A-Z][a-z]+[A-Z]", p):
            preserve = True
        elif re.match(r"^[A-Z][A-Za-z0-9]*\d", p):
            preserve = True
        elif re.match(r"^\d+[A-Za-z]+$", p):
            preserve = True
        elif len(p) == 1 and p.isupper() and p.isalpha():
            preserve = True
        elif re.match(r"^[\u0370-\u03ff]+$", p):
            # Greek letter: preserve original case
            preserve = True
        if preserve:
            new_parts.append(p)
            continue
        if i == 0 and is_start:
            new_parts.append(p[0].upper() + p[1:] if len(p) > 1 else p.upper())
        else:
            new_parts.append(p.lower())
    return sep.join(new_parts)

def _is_legislation_act(words: List[str], idx: int) -> bool:
    """Return True when the word at ``idx`` follows a legislation acronym context.

    Matches a preceding regulator acronym (AI, EU, GDPR, ...) or two
    preceding words that are both known acronyms.
    """
    if idx == 0:
        return False
    prev = words[idx - 1]
    if prev in {"AI", "EU", "US", "UK", "HIPAA", "GDPR", "DMCA", "COPPA", "CCPA", "FERPA", "SOX"}:
        return True
    if idx >= 2 and words[idx - 2] in ACRONYMS and prev in ACRONYMS:
        return True
    return False

def _preprocess_math(text: str) -> str:
    """Replace letter-attached ``$^2$``/``$^3$`` superscripts with Unicode ² and ³."""
    # Normalize "C$^3$"-style LaTeX so the tokenizer treats it as a single word.
    text = re.sub(r"([A-Za-z])\$\^3\$", r"\1³", text)
    text = re.sub(r"([A-Za-z])\$\^2\$", r"\1²", text)
    return text

def _postprocess_math(text: str) -> str:
    """Restore Unicode ³ and ² to ``$^3$`` and ``$^2$`` LaTeX superscripts."""
    text =text.replace("³", "$^3$").replace("²", "$^2$")
    return text

def _find_clause_start(toks: List[str], start_idx: int) -> Optional[int]:
    """Find index of the first word to capitalize in a clause starting at start_idx."""
    i = start_idx
    while i < len(toks):
        t = toks[i]
        if not t.strip() or t in {'"', "'", "“", "”", "`", "‘", "’", "(", "["}:
            i += 1
            continue
        if re.match(r"^\d+$", t):
            j = i + 1
            while j < len(toks) and not toks[j].strip():
                j += 1
            if j < len(toks) and toks[j] in {".", ")", ":"}:
                i = j + 1
                continue
        if _is_wordlike(t):
            return i
        return None
    return None

def _fix_sentence_case(text: str, paren_axis: Optional[str] = None) -> str:
    """Transform a heading text into sentence-case form (H3+ rule)."""
    # Stash math spans so tokenizer doesn't touch chars inside $...$
    math_spans: List[str] = []
    def stash(m):
        """Save a ``$...$`` span and return an indexed placeholder for it."""
        math_spans.append(m.group(0))
        return f"\x00MATHSPAN{len(math_spans) - 1}\x00"
    text = re.sub(r"\$[^$]+\$", stash, text)

    toks = [t for t in TOKEN_RE.findall(text) if t != ""]
    sentence_starts = set()
    first_idx = _find_clause_start(toks, 0)
    if first_idx is not None:
        sentence_starts.add(first_idx)
    for i, t in enumerate(toks):
        if t == ":":
            colon_idx = _find_clause_start(toks, i + 1)
            if colon_idx is not None:
                sentence_starts.add(colon_idx)
    words_only = [(i, t) for i, t in enumerate(toks) if _is_wordlike(t)]
    word_idx_map = {tok_idx: word_i for word_i, (tok_idx, _) in enumerate(words_only)}
    words_only_list = [t for _, t in words_only]

    out: List[str] = []
    prev_word: Optional[str] = None
    for i, t in enumerate(toks):
        if _is_wordlike(t):
            w = t
            is_start = i in sentence_starts
            wi = word_idx_map[i]
            # 1. Whole-word proper noun
            if _is_proper_whole(w):
                out.append(w); prev_word = w; continue
            # 2. Compound product/benchmark name (lookahead or lookbehind)
            next_word = words_only_list[wi + 1] if wi + 1 < len(words_only_list) else None
            if next_word and w[0].isupper() and (w, next_word) in COMPOUND_NAMES:
                out.append(w); prev_word = w; continue
            if prev_word and w[0].isupper() and (prev_word, w) in COMPOUND_NAMES:
                out.append(w); prev_word = w; continue
            # 3. Legislation Act/Law in proper-noun context
            if w in {"Act", "Law", "Rule", "Theorem", "Principle", "Axiom", "Directive", "Regulation"} and wi > 0:
                if prev_word and prev_word.endswith("'s") and prev_word[0].isupper():
                    out.append(w); prev_word = w; continue
                if _is_legislation_act(words_only_list, wi):
                    out.append(w); prev_word = w; continue
            # 4. Hyphenated compound §10.8
            if ("-" in w or "–" in w) and "/" not in w and "." not in w:
                hres = _case_hyphenated(w, is_start)
                if hres is not None:
                    out.append(hres); prev_word = w; continue
            # 5. Generic proper-noun patterns
            if _is_proper_generic(w):
                out.append(w); prev_word = w; continue
            # 6. Sentence start
            if is_start:
                out.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
                prev_word = w; continue
            # 7. D·A·M axis
            if w in DAM_AXES and paren_axis == w:
                out.append(w); prev_word = w; continue
            # 8. Default lowercase
            out.append(w.lower()); prev_word = w
        else:
            out.append(t)
    result = "".join(out)
    # Restore math spans
    for i, span in enumerate(math_spans):
        result = result.replace(f"\x00MATHSPAN{i}\x00", span)
    return result


def is_exempt_heading(text: str) -> bool:
    """Check if a section heading is exempt from case enforcement."""
    return text == "Purpose" or text in SKIP_HEADINGS or text in SKIP_TITLES


def is_exempt_callout_title(text: str) -> bool:
    """Check if a callout title is exempt from case enforcement."""
    return text in SKIP_CALLOUT_TITLES or text in SKIP_TITLES or text in SKIP_HEADINGS


def transform_sentence_case(text: str, is_callout: bool = False) -> str:
    """Transform heading or callout title text into sentence-case form.

    Handles math spans ($...$, $^2$, $^3$), Greek tokens, parenthetical axes,
    acronyms, compound names, and exemptions. If text is exempt, returns original text.
    """
    if is_callout:
        if is_exempt_callout_title(text):
            return text
        axis = _parenthetical_axis(text)
        return _fix_sentence_case(text, axis)

    if is_exempt_heading(text):
        return text

    axis = _parenthetical_axis(text)
    pre_text = _preprocess_math(text)
    new_text_raw = _fix_sentence_case(pre_text, axis)
    return _postprocess_math(new_text_raw)


def _strip_ignore(src: str) -> set:
    """Return line numbers (1-indexed) to skip: code fences, HTML comments, YAML front matter."""
    src_no_html = re.sub(
        r"<!--.*?-->", lambda m: "\n" * (m.group(0).count("\n")), src, flags=re.DOTALL,
    )
    lines = src_no_html.split("\n")
    skip = set()
    in_fence = False
    in_yaml = False
    for i, line in enumerate(lines, 1):
        if i == 1 and line.strip() == "---":
            in_yaml = True; skip.add(i); continue
        if in_yaml:
            skip.add(i)
            if line.strip() == "---":
                in_yaml = False
            continue
        if re.match(r"^```", line):
            in_fence = not in_fence; skip.add(i); continue
        if in_fence:
            skip.add(i)
    return skip


def _process_file(path: str, dry_run: bool = True) -> List[Tuple[int, str, str]]:
    """Process a single .qmd file. Returns (line, old_line, new_line) tuples for H3+ violations."""
    with open(path) as fh:
        src = fh.read()
    skip = _strip_ignore(src)
    lines = src.split("\n")
    changes: List[Tuple[int, str, str]] = []
    for i, line in enumerate(lines, 1):
        if i in skip:
            continue
        m = HEADING_RE.match(line)
        if not m:
            continue
        hashes, text, attrs = m.group(1), m.group(2).strip(), (m.group(3) or "")
        level = len(hashes)
        if level <= 2:
            continue
        if is_exempt_heading(text):
            continue
        new_text = transform_sentence_case(text, is_callout=False)
        if new_text != text:
            new_line = f"{hashes} {new_text}{attrs}"
            changes.append((i, line.rstrip(), new_line))
            if not dry_run:
                lines[i - 1] = new_line
    if changes and not dry_run:
        with open(path, "w") as fh:
            fh.write("\n".join(lines))
    return changes


# ─── CLI: HeadingsCommand ────────────────────────────────────────────────────

class HeadingsCommand:
    """Native ``binder headings`` command group."""

    def __init__(self, config_manager, chapter_discovery):
        """Store the shared config manager and chapter discovery helpers."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, args: List[str]) -> bool:
        """Parse ``binder headings`` arguments and dispatch to check, dry-run, or apply.

        With no subcommand (or ``help``) prints help and returns True. Returns
        False on an argparse error (True for ``-h``/``--help``) or when
        ``check`` finds violations.
        """
        if args == ["help"]:
            self._print_help()
            return True

        parser = argparse.ArgumentParser(
            prog="binder headings",
            description="Heading-case enforcement (MIT Press §10.3.1)",
        )
        parser.add_argument(
            "subcommand",
            nargs="?",
            choices=["check", "dry-run", "apply"],
            help="Subcommand to run",
        )
        parser.add_argument("--path", default=None, help="File or directory")
        book_dir = getattr(self.config_manager, "book_dir", None)
        add_volume_flags(parser, book_dir=book_dir, include_all=True)

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        if not ns.subcommand:
            self._print_help()
            return True

        if ns.path and not Path(ns.path).exists():
            # Falling back to the whole book here would let a mistyped
            # `headings apply --path` rewrite every chapter.
            console.print(f"[red]❌ --path not found: {ns.path}[/red]")
            return False
        vols = selected_volumes(ns, default_all=False, book_dir=book_dir)
        files = self._resolve_files(ns.path, ns.vol1, ns.vol2, volumes=vols)

        if ns.subcommand == "check":
            return self._run_check(files)
        if ns.subcommand == "dry-run":
            return self._run_dry_run(files)
        if ns.subcommand == "apply":
            return self._run_apply(files)
        return False

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _print_help(self) -> None:
        """Print the subcommand table, usage examples, and the style-guide reference."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Subcommand", style="cyan", width=14)
        table.add_column("Description", style="white", width=60)
        table.add_row("check", "Validate headings; exit 1 on any violation")
        table.add_row("dry-run", "Preview changes across the whole book")
        table.add_row("apply", "Rewrite headings in place to compliance")
        console.print(Panel(table, title="binder headings <subcommand>", border_style="cyan"))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder headings check[/cyan]")
        console.print("  [cyan]./binder/binder headings dry-run[/cyan]")
        console.print("  [cyan]./binder/binder headings apply[/cyan]")
        console.print()
        console.print("[dim]Rule reference: the project prose style guide §10.3.1[/dim]")
        console.print()

    # ------------------------------------------------------------------
    # File resolution
    # ------------------------------------------------------------------

    def _resolve_files(
        self,
        path: Optional[str],
        vol1: bool = False,
        vol2: bool = False,
        *,
        volumes: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """Return the sorted ``.qmd`` files to process, skipping generated trees.

        An existing ``--path`` file or directory wins (``run`` rejects one
        that does not exist). Otherwise collects ``.qmd`` files for the
        selected volume(s) (or the whole book) under the book directory via
        ``iter_qmd_files``.
        """
        if path:
            p = Path(path)
            if p.is_file():
                return [str(p)]
            if p.is_dir():
                return [str(f) for f in iter_qmd_files(p)]
        book_dir = self.config_manager.book_dir
        if volumes is not None:
            chosen = list(volumes)
        else:
            chosen = [vol for vol, flag in (("vol1", vol1), ("vol2", vol2)) if flag]
        roots = [book_dir / vol for vol in chosen] if chosen else [book_dir]
        out: List[Path] = []
        seen: set[Path] = set()
        for root in roots:
            for f in iter_qmd_files(root):
                if f not in seen:
                    seen.add(f)
                    out.append(f)
        return sorted(str(f) for f in out)

    # ------------------------------------------------------------------
    # Subcommand runners
    # ------------------------------------------------------------------

    def _run_check(self, files: List[str]) -> bool:
        """Validate; return True on pass, False on fail. Prints diagnostic on fail."""
        violations = find_violations(files)
        if not violations:
            console.print(f"[green]✓ headings: {len(files)} file(s) checked, no heading-case violations[/green]")
            return True
        # Group by file
        by_file: dict = {}
        for v in violations:
            by_file.setdefault(v.path, []).append(v)
        console.print(
            f"\n[red]❌ Heading-case violations detected: {len(violations)} "
            f"heading(s) in {len(by_file)} file(s).[/red]"
        )
        console.print(
            "   The MIT Press style requires: H1/H2 headline case; H3+ sentence case."
        )
        console.print(
            "   See [cyan]the project prose style guide §10.3.1[/cyan] for the rule + exceptions.\n"
        )
        for fpath, viols in by_file.items():
            short = fpath.replace("books/", "")
            console.print(f"  [bold]{short}[/bold]")
            for v in viols:
                console.print(f"    L{v.line}")
                console.print(f"      [dim]current:[/dim]  {v.current[:140]}")
                console.print(f"      [dim]expected:[/dim] {v.expected[:140]}")
        console.print("\n   [cyan]Fix:[/cyan] ./binder/binder headings apply")
        console.print("   Or manually edit the headings to match the expected form.\n")
        return False

    def _run_dry_run(self, files: List[str]) -> bool:
        """Print the heading changes ``apply`` would make, grouped by file; always returns True."""
        violations = find_violations(files)
        if not violations:
            console.print("[green]✓ DRY RUN — no changes needed. 0 violations.[/green]")
            return True
        by_file: dict = {}
        for v in violations:
            by_file.setdefault(v.path, []).append(v)
        console.print(
            f"[yellow]DRY RUN — would change {len(violations)} heading(s) "
            f"across {len(by_file)} file(s).[/yellow]\n"
        )
        for fpath, viols in by_file.items():
            short = fpath.replace("books/", "")
            console.print(f"\n[bold]== {short} ({len(viols)} changes) ==[/bold]")
            for v in viols:
                console.print(f"  L{v.line}")
                console.print(f"    [red]-[/red] {v.current[:140]}")
                console.print(f"    [green]+[/green] {v.expected[:140]}")
        console.print()
        return True  # dry-run is informational; always returns success

    def _run_apply(self, files: List[str]) -> bool:
        """Rewrite H3+ heading violations in place, print change counts, and return True."""
        files_changed, total_changes = apply_fixes(files)
        console.print(
            f"[green]APPLIED — changed {total_changes} heading(s) "
            f"across {files_changed} file(s).[/green]"
        )
        return True
