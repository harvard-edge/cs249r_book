# Public maintenance workflow

From the standalone source directory, use `python -m mlsys_taxonomy review REVIEW.json OUTPUT_DIR [--apply]`. In a full MLSysBook checkout, use `python3 binder/tools/audit/review_taxonomy.py REVIEW.json OUTPUT_DIR [--apply]` from the repository root for the additional chapter checks. Omit `--apply` to inspect the candidate first. Each change requires its exact baseline, sources with locators and support, rationale, reviewer identity and kind, and all baseline incident relationship IDs. Application validates the candidate before replacing files and preserves originals for recovery. It does not commit or publish.

| Operation | Representation and required decision |
|---|---|
| Correct | `operation: update` (the default), with changed fields only. Labels, definitions, alias removals, home, family, scope, and relationship wording, conditions, type, or endpoints are supported. Identity cannot be rewritten. |
| Correct a reading guide | Use an update with the exact previous values of all edited fields in `before` and their replacements in `fields`. A `subjects` update can correct `definition`, `includes`, `excludes`, or `book_chapters` together for one subject ID. A `gaps` update requires the revised `reason` and may also narrow the `topic` of an existing gap ID. Other selectors are `path_steps` with `path-id/subject-id` and `why`, and `guide_notes` with `symptoms_note` as both ID and field. Supply an empty incident list. These updates preserve path order, membership and classification. |
| Add a reading | Add a complete `field_sources` record. Cite its unique URL in the evidence and reference its ID from a concept or relationship in the resulting draft. Existing readings retain their identities. |
| Resolve a gap | Use `collection: gaps`, `operation: resolve`, the entire original gap in `before`, and `fields: {"resolved_by": "mlsys.concept"}`. Explain which part of the definition addresses the gap and cite supporting evidence. The concept must be active at the end of the review. The replay retains the decision. If only part is covered, update the remaining `topic` and `reason` instead. |
| Add | `operation: add`, a previously unused `id`, `before: null`, and the complete new record in `fields`. Repeat the same identifier in `fields.id`. New aliases require per-term decisions. Evidence must establish a distinct meaning and a useful classification boundary. |
| Move | Update `home`, with an impact record. Check subject-tagged consumers; an unchanged identifier does not prove that existing subject assignments are correct. |
| Split | Keep the historical identifier on its principal retained meaning, add the separated concept, and explicitly update affected edges. Record the changed scope and all affected assignments; never automatically duplicate historical tags onto both successors. The coalescing review is the worked example. |
| Merge or retire | `operation: retire` on a concept, with `fields: {"replaced_by": "mlsys.active-id"}`. Explicitly rewire or remove every incident edge in the same review. The retired record and former term provenance remain in history. A retirement cannot point to itself or another retired concept. |
| Remove an edge | `operation: remove`, exact before record, empty `fields`, and a source-backed reason. Withdrawal of an unsupported claim does not assert that the opposite claim is true. |
| Draft version | An optional top-level `release` object records `from`, `to`, and `rationale`; the version must advance and retain `-draft`. First register the version in `FrameworkVersionEnum` and the schema's top-level version, then validate the complete candidate. |
| Archive | After build/check, run `python3 binder/tools/audit/archive_taxonomy.py OUTPUT_DIR [--compare PREVIOUS_JSON]`. The new directory pins the source, provenance, methodology, schema, public ZIP and generated downloads by hash. Pass an earlier public `mlsys-taxonomy.json` to save `changes.json` with the two file hashes, added and removed keys, and before and after values for changed fields. Relationships use ordered endpoint pairs. An absent list of reviewed search terms counts as empty. Existing snapshots are never intentionally overwritten. |

Lifecycle changes additionally require `impact` with nonempty `classification`, `assignments`, and `relationships` explanations. Relationships still use controlled relation/kind pairs and valid endpoints. The full schema and graph validator remains the authority for candidate structure. Sparse edges are review diagnostics, not a reason to invent relationships.

Run the taxonomy build/check, coverage/agreement recomputation, regression tests, StaffML strict validation, and rendering checks after a substantive change. Review the generated assignment inventory for moves and scope changes. The tool does not silently rewrite books, questions, or historical evaluation judgments. Historical agreement data remains historical; create new evaluation records after meaning changes.

Record the version and canonical source SHA-256 for vocabulary changes. For a review, also record the ZIP digest from `candidate_sha256` in the frozen manifest. A correction to generated counts can change the ZIP without changing the vocabulary. Repeated draft revisions therefore remain distinguishable even before a version increment. Archive availability, hosting redirects, DOI registration, and deployment require separate verification on the actual publication service.

This interface deliberately cannot declare a normative or independently reviewed release. Human review and evaluation must actually occur, and the existing reviewed-release governance gate remains in force. The public draft process has no mandatory model-family quorum. Historical campaigns remain replayable under their original rules; their study-specific conditions are not standards requirements.

For an added or reclassified entry term, include `terms: {"term": {"kind": "narrower", "rationale": "..."}}` on the concept change, with source evidence. Allowed kinds are synonym, acronym, narrower, broader, implementation, and related. Every added alias requires a decision; unchanged terms can be classified with empty `fields`. Only explicit synonym/acronym decisions emit SKOS alternative labels. Other terms remain retrieval entries.

A related term may include an ordered list of other active concept IDs in
`see_also`. An exact search shows those definitions alongside the original
entry. For example, the [goodput review](book-alignment/accepted-search-referrals.json)
distinguishes fleet capacity from allocated time and statistical progress.
The referrals guide retrieval only. They create no field relationships or
chapter assignments. Revisit incoming referrals before retiring a concept.
