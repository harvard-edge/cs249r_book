"""Preview and apply reviewed draft corrections with a replayable history.

The two source files are replaced separately. An ordinary installation error
restores their original bytes. Keep the preview directory for crash recovery.
"""

import argparse
from collections.abc import Callable
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import yaml

from .field_graph import load_field, load_taxonomy_yaml
from .standalone import stage_inputs
from .evaluation.agreement import agreement_report
from .evaluation.coverage import coverage_report
from .vocabulary import history, provenance, records, schema
from .vocabulary.editorial import advance_provenance, apply_review

FILES = ("taxonomy.yml", "provenance.yml")


class LiteralDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def dump(doc):
    return yaml.dump(
        doc, Dumper=LiteralDumper, sort_keys=False, allow_unicode=True, width=120
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def leading_comments(raw: bytes) -> bytes:
    """Preserve the introductory YAML comments without copying any data keys."""
    end = 0
    for line in raw.splitlines(keepends=True):
        if line.strip() and not line.lstrip().startswith(b"#"):
            break
        end += len(line)
    return raw[:end]


def prepare(root, review):
    provenance.validate_term_provenance_sidecar(root)
    taxonomy = root / "taxonomy"
    before = {name: (taxonomy / name).read_bytes() for name in FILES}
    doc = load_taxonomy_yaml(taxonomy / FILES[0])
    sidecar = load_taxonomy_yaml(taxonomy / FILES[1])
    candidate = apply_review(doc, review)
    raw = leading_comments(before[FILES[0]]) + dump(candidate)
    entry = {
        "mode": "editorial-review",
        "campaign_id": "editorial-"
        + digest(records.canonical_taxonomy_json(review).encode()),
        "baseline_taxonomy_sha256": digest(before[FILES[0]]),
        "post_apply_taxonomy_sha256": digest(raw),
        "baseline_non_guides_taxonomy_sha256": records.compute_non_guides_taxonomy_sha256(
            doc
        ),
        "post_non_guides_taxonomy_sha256": records.compute_non_guides_taxonomy_sha256(
            candidate
        ),
        "baseline_term_provenance_sha256": digest(before[FILES[1]]),
        "prior_sidecar_content_sha256": sidecar["sidecar_content_sha256"],
        "previous_campaign_entry_sha256": sidecar["applied_campaigns"][-1][
            "campaign_entry_sha256"
        ],
        "taxonomy_schema_script_sha256": digest(Path(schema.__file__).read_bytes()),
        "taxonomy_implementation_sha256": records.compute_implementation_sha256(root),
        "replayed_patch": deepcopy(review),
    }
    entry["campaign_entry_sha256"] = records.compute_campaign_entry_sha256(entry)
    replay = history.load_genesis_baseline_taxonomy(root)
    state = history.init_genesis_provenance_state(replay)
    burned = history._load_burned_clusters(root)
    for old in sidecar["applied_campaigns"]:
        previous = deepcopy(replay)
        if old["mode"] == "editorial-review":
            replay = apply_review(replay, old["replayed_patch"])
        else:
            history.replay_patch_on_taxonomy_doc(
                replay, old["replayed_patch"], old["mode"]
            )
        provenance.replay_provenance_step(
            state, previous, replay, old, burned_doc=burned
        )
    advance_provenance(state, entry)
    after_prov = provenance.build_provenance_doc_from_state(
        state,
        taxonomy_version=candidate["version"],
        taxonomy_sha256=digest(raw),
        non_guides_taxonomy_sha256=entry["post_non_guides_taxonomy_sha256"],
        applied_campaigns=sidecar["applied_campaigns"] + [entry],
    )
    after = {FILES[0]: raw, FILES[1]: dump(after_prov)}
    return before, after


def validate_candidate(stage: Path, after: dict, book_graph=None) -> None:
    """Check the complete candidate in the disposable input tree."""
    for name in FILES:
        (stage / "taxonomy" / name).write_bytes(after[name])
    provenance.validate_term_provenance_sidecar(stage, verify_live_script_digests=True)
    field = load_field(stage, book_graph(stage) if book_graph else None)
    if not field or not field.get("framework"):
        raise ValueError("Expected a unified ML Systems Taxonomy")
    for report in (coverage_report(stage), agreement_report(stage)):
        if report["errors"]:
            raise ValueError("\n".join(report["errors"]))


def install(root, before, after, *, source=None):
    """Guard concurrent edits and recheck the installed history before returning."""
    folder = source if source is not None else root / "taxonomy"
    paths = {name: folder / name for name in FILES}
    if any(
        paths[name].is_symlink() or paths[name].read_bytes() != before[name]
        for name in FILES
    ):
        raise ValueError("Source changed after preview; prepare a fresh review")
    try:
        for name in FILES:
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(after[name])
            try:
                temporary.chmod(paths[name].stat().st_mode & 0o777)
                os.replace(temporary, paths[name])
            finally:
                temporary.unlink(missing_ok=True)
        if source is not None:
            # Re-read the installed files under the canonical paths used in receipts.
            stage_inputs(source, root)
        provenance.validate_term_provenance_sidecar(root)
    except Exception:
        for name in FILES:
            paths[name].write_bytes(before[name])
        raise


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("review", type=Path, metavar="REVIEW.json")
    parser.add_argument(
        "output",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Fresh directory for originals and candidate",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Install the validated candidate after saving the originals",
    )


def run_review(
    source: Path,
    args: argparse.Namespace,
    *,
    book_graph: Callable[[Path], dict] | None = None,
) -> None:
    """Use an isolated review tree even when the source folder has been renamed."""
    review = records.json_loads_strict(
        args.review.read_text(encoding="utf-8"), str(args.review)
    )
    with tempfile.TemporaryDirectory(prefix="taxonomy-review-") as temporary:
        stage = Path(temporary).resolve()
        stage_inputs(source, stage)
        # The implementation fingerprint includes canonical relative paths.
        # Only the vocabulary modules participate, never the optional adapter.
        package = stage / records.IMPLEMENTATION_DIR
        package.mkdir(parents=True)
        for module in Path(schema.__file__).parent.glob("*.py"):
            shutil.copyfile(module, package / module.name)

        # Binder also compares the evidence ledger with its Git baseline.
        root = source.parent if book_graph else stage
        before, after = prepare(root, review)
        validate_candidate(stage, after, book_graph)
        args.output.mkdir(parents=True, exist_ok=False)
        for name in FILES:
            (args.output / ("original-" + name)).write_bytes(before[name])
            (args.output / name).write_bytes(after[name])
        if args.apply:
            install(root, before, after, source=None if book_graph else source)
    print(
        "Applied validated review."
        if args.apply
        else "Validated preview; canonical files unchanged."
    )
    print(f"Candidate and originals: {args.output}")
