# Editorial review record

These packets document targeted review of the existing vocabulary. The packets retain original proposals; accepted reviews and the provenance chain record applied changes. None constitutes release approval. Each packet distinguishes checked sources, editorial inferences, and deferred decisions. No packet establishes exhaustive coverage, independent human validation, or cross-family agreement.

| Packet | Scope | Status |
|---|---|---|
| [Production decisions](production.md) | Data discovery, training, deployment, and cost | Model-assisted comparison with an external engineering checklist |
| [Research and teaching boundaries](frontier.md) | Definitions, technical readings, book proposals, and the EuroMLSys check | Model-assisted review of the draft, with limitations recorded |
| [Adoption and interoperability](adoption.md) | Generic relationships, search terms, and a trial MeSH mapping | Corrections applied, independent human review pending |
| [Search referrals](book-alignment/accepted-search-referrals.json) | Goodput measures, grader isolation, and recovery demonstrations | Model-reviewed search links with sources and definitions. No synonym or hierarchy change. |
| [Structured generation](structured-generation/REVIEW.md) | Constraints, decoding, sampling, validation, and stopping | Selected definition and edge boundary corrections applied; sampling conditions qualified; alias treatment remains open |
| [Mechanism boundaries](mechanism-boundaries/REVIEW.md) | Sparse attention, memory coalescing, and interrupt latency | Sparse-attention and interrupt-latency corrections applied; combined memory entry deferred |
| [Method variants](method-variants/REVIEW.md) | Conformal prediction, export, numerical formats, encoders, sharing, and vector indexes | Definition, alias, and condition corrections applied; export/JIT edge deferred |
| [Safety and reliability](safety-reliability/REVIEW.md) | Functional insufficiency, failure domains, and tolerable risk | Terminology corrections applied; safety-method relationships need further evidence |
| [Standards sources](standards-check.md) | Selected NISO clauses, ISO scope, and SKOS representation | Limited primary-source check; no full conformance audit |

The JSON packets preserve the original records and their incident relationships. Their verifiers validate the archived, hash-pinned baseline in `baseline-2026-11-04.yml.gz` and check inventory completeness. This is mechanical reproducibility of a review packet, not proof that another reviewer will reach the same conclusions.

See [the recorded dispositions](dispositions.md) for retained placements, unresolved scope decisions, preexisting staged proposals, and repeatability limits.

## Readiness assessment

The [publication readiness report](publication-readiness.md), [inventory](inventory.json), and [manifest](candidate-manifest.json) describe an earlier candidate. Their checks apply only to the recorded hashes. Use the [review protocol](human-review.md) to generate an inventory and reviewer sheets for the draft under consideration.

Historical study artifacts remain preserved with their limitations. The current review does not reconstruct missing unseal events or certify earlier reported metrics. Publication and external communications require approval of the concrete result.

The earlier packet statuses describe their original review scopes. The subsequent [boundary decisions](boundary-resolution/accepted-boundaries.json), [entry-term decisions](boundary-resolution/accepted-entry-terms.json), and [current dispositions](dispositions.md) supersede their deferred content decisions. The [maintenance guide](lifecycle.md) explains how to record and compare later changes.
