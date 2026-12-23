# Can another course use the taxonomy?

This December 2026 review concerns an editorial draft. The textbook supplies use cases and passages. It does not define the limits of the discipline. A stable tag should still make sense in another course, a research index, or a technical design review.

## Where the hierarchy matters

The matrix answers “Where should I look?” Its groups, areas, and subjects are SKOS collections. A technique, its cost, and a failure mode may belong in the same collection. A broader concept makes a stronger claim. Every instance of the narrower concept must also be an instance of the broader one. A conditional engineering claim needs a named relation and a condition.

Two independent model-assisted reviews received the definitions and predicates for every `specializes` edge, without each other's decisions. A separate pass examined records with search terms for competing meanings. The reviews were challenges to the draft. Neither majority agreement nor a lack of objections constitutes acceptance. The [provenance record](../provenance.yml) preserves the prior assertions, evidence locators, rationales, and accepted changes.

| Challenge | Decision and diagnostic example |
|---|---|
| Model FLOPs utilization | Withdraw the hierarchy edge to resource utilization. An accelerator can stay occupied while recomputing activations. [PaLM, Appendix B](https://arxiv.org/pdf/2204.02311) excludes that additional work from the model numerator. |
| Mode collapse | Withdraw the hierarchy edge to training instability. A generator can repeatedly produce the same few outputs while the loss appears stable. |
| Architecture search, confidential computing, federated averaging | Use `uses`. A search may encode architectures as hyperparameters. Confidential computing relies on isolation. A federated protocol may use local SGD. |
| Causal language modeling, reference scoring, early stopping, dual-rate policies | Use `implements` under stated conditions. Check where targets originate, how scores aggregate, whether stopping controls fitting, and which controller receives feedback. |
| Fault tree analysis | Retain the scoped hazard-analysis link. This entry explicitly starts from an undesired hazardous event. A reliability tree for an ordinary service outage is outside that definition. Revisit if the entry expands to general dependability analysis. |

## Search terms and competing senses

- Search **DP** to see the two qualified entries. Choose data parallelism for gradient exchange across replicas and differential privacy for a guarantee about neighboring datasets.
- [Covariate shift](https://www.jmlr.org/papers/v8/sugiyama07a.html) and [label shift](https://proceedings.mlr.press/v80/lipton18a.html) have different invariants. Each is a narrower case of distribution shift. A question asking how to estimate deployment priors can warrant the separate estimation concept.
- Find a queue under **queue overflow** and performance-model error under **simulator validation error**. Separate whole-machine idle power from circuit leakage. Redacting identifiers alone cannot establish anonymity. A data protection impact assessment and an assessment of automated decisions can have different triggers and subjects.
- Keep ANN, EP, HIL, SIL, ASIL, and SPI available for discovery in their current contexts. Outside usage can suggest neural networks, alternative forms of parallelism, simulation, or a hardware interface. Test those queries with instructors before promoting any of these strings to equivalent labels.
- Gating, transfer time, continual pretraining, majority voting, shielding, and ML goodput can denote several mechanisms or quantities. Check the routing scope, transfer model, update regime, aggregation task, control boundary, or denominator before tagging. Retain these retrieval paths pending observations of actual search failures. In particular, distinguish the time a job retains from fleet-wide productive capacity.

A reviewed term's `kind` describes the term relative to its record. A classification of `narrower` does not create a separate SKOS concept. Only reviewed synonyms and acronyms qualify for `skos:altLabel`. Each remaining alias supports retrieval. This pass does not establish lexical equivalence for the rest of the vocabulary.

## Trial mapping to MeSH

Source **ML Systems Taxonomy 0.4-draft**, [revision recorded in the history](../provenance.yml) `urn:sha256:11ddea44b5c0ac0e52821267c8aac657eccd5cc5a14ac45a416dfb5953aaf39d`. Target **NLM MeSH Descriptor Data 2027**, as displayed by the linked records on December 13, 2026. The reviewer was a model-assisted terminology editor. These are proposals for human review. The published graph asserts no cross-vocabulary equivalence from this exercise.

| Local concept | MeSH record | Proposal from local to MeSH | Evidence and boundary |
|---|---|---|---|
| `mlsys.supervised-learning` | [D000069553](https://meshb.nlm.nih.gov/record/ui?ui=D000069553) | `skos:closeMatch` | Both use targets paired with examples. The descriptor’s entry terms also cover strategies we index separately. |
| `mlsys.semi-supervised-learning` and `mlsys.active-learning` | [D000069553](https://meshb.nlm.nih.gov/record/ui?ui=D000069553) | Withhold equivalence | The descriptor indexes both terms. Mixed supervision and selecting which examples to label support different engineering decisions. A reverse lookup cannot reconstruct the original choice. |
| `mlsys.unsupervised-learning` | [D000069558](https://meshb.nlm.nih.gov/record/ui?ui=D000069558) | Withhold mapping | The local scope includes finding structure without supplied targets. The MeSH note emphasizes prediction and paired data. Test clustering and representation learning separately. |
| `mlsys.reinforcement-learning` | [D000098408](https://meshb.nlm.nih.gov/record/ui?ui=D000098408) | `skos:closeMatch` | Both cover learning from action consequences. The local definition permits logged observations without requiring ongoing interaction. |
| `mlsys.gan` | [D000098427](https://meshb.nlm.nih.gov/record/ui?ui=D000098427) | `skos:relatedMatch` | Both rely on a generator and a discriminator. The MeSH scope explicitly calls out unsupervised learning. The local entry also permits conditioning on supplied labels. |

Before importing a mapping, freeze both versions, have a second indexer test retrieval in both directions, and record disagreements. A reverse lookup that merges distinct engineering tasks is a reason to withhold `exactMatch`. Recheck these proposals whenever either vocabulary changes. See the [SKOS mapping properties](https://www.w3.org/TR/skos-reference/#mapping).

## What remains open

The declared gaps, pending chapter proposals and disputed search terms serve different purposes. Keep a gap visible until the independent sources, scope, home, and relationships support admitting a concept. A chapter-specific teaching device can stay in its volume. A classroom search failure may need only a better entry term. The [pilot](human-review.md) separates these outcomes and keeps the original judgments.

A public standard would also require independent participation in editorial decisions, a documented process for objections and appeals, and evidence of use beyond the originating books. Passing the exchange and rendering checks does not establish those outcomes.

## Evidence for the declared gaps

The source file records these topics as candidates. The studies below give instructors concrete tests for a future inclusion decision. A research demonstration and a deployable engineering rule require different evidence.

| Candidate | Field evidence | Question to settle before admitting a tag |
|---|---|---|
| Photonic compute | [Photonic accelerator](https://www.nature.com/articles/s41586-025-08786-6) and [hybrid matrix multiplication](https://www.nature.com/articles/s41467-025-62586-0) | Can the exercise account for conversion, data movement, and numerical error when comparing arithmetic paths? Keep optical transport separate. |
| Verifiable ML computation | [Mystique](https://www.usenix.org/system/files/sec21-weng.pdf) and [zkGPT](https://www.usenix.org/conference/usenixsecurity25/presentation/qu-zkgpt) | Specify the computation and the commitments the verifier checks. Evidence for correct inference alone does not prove that training data were forgotten. Evaluate a narrower inference entry first. |
| Decoded-video reuse | [Reuse of partially augmented samples](https://www.usenix.org/conference/atc21/presentation/lee) | Which frame selections, decoding parameters, and augmentation choices must match? The general reuse mechanism alone does not establish a video-specific concept. |
| Reasoning-trace monitoring | [Monitorability evaluation](https://openai.com/index/evaluating-chain-of-thought-monitorability/) and [faithfulness experiments](https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning) | Can a reviewer distinguish detecting an observable warning sign from inferring why a model acted? Measure missed detections separately from explanations that omit a causal factor. |

## Effect on the textbook

The search-term edits reopened mappings involving replication, privacy, queues, simulator fidelity and impact assessment. The review checked the cited passages against the preferred definition in each case. For example, replica updates concern the data-parallel sense of DP. The worker-burden and bystander examples concern the scope of decisions that affect people. Simulator comparisons concern agreement with reference behavior. These meanings and the primary homes stayed fixed.

Untargeted chapter proposals depend on the entire vocabulary inventory. The new search terms supply no new mechanism for those proposals. Book-specific teaching structures, including the fleet stack and the physical AI machine card, retain their local role. The chapter ledger preserves the original rationales and evidence, updates the affected vocabulary fingerprints and keeps the automated reviewer designation. Human reconciliation remains open.
