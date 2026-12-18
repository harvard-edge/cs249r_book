# Can an engineering team use the vocabulary?

A team has a prediction that takes too long for an interactive request. It could submit one job and fetch the result later. It could also combine many inputs and run a scheduled job. **Asynchronous inference** describes the contract with the caller. **Batch inference** describes how the work runs. A service can do both. Engineers who tag designs along these lines can find a relevant alternative without knowing which product another team deployed.

## How to repeat the comparison

The [production checklist](../coverage/production-practices.yml) follows the practice IDs in the [AWS Machine Learning Lens lifecycle index](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/best-practices-by-ml-lifecycle-phase.html) as consulted on December 13, 2026. Each row asks an engineering question about one decision in a practice. To examine a judgment, find its ID on the source page, read the question, and compare the cited definitions with the decision someone needs to make.

Use `./binder/binder concepts coverage --check` to validate references and reproduce the distribution of judgments. A covered question has a concept that explains the central decision. A partial result identifies a useful subject but leaves a distinction open. A missing result has no suitable subject. A question outside the field stays in the record but falls outside the coverage denominator.

Independent model reviews screened the index for missing concepts. A second review challenged the proposed entries and read the relationships in both directions. Editorial judgment determined the final scope. The questions helped shape the vocabulary, so the checklist is a design input. The results describe these questions only. They cannot establish compliance with a provider's guidance or predict how well people will use the taxonomy.

## Cases that changed the draft

| Decision | What a useful tag distinguishes | Technical evidence |
|---|---|---|
| Find a suitable training dataset | A data catalog makes assets discoverable. Lineage traces their origin. A datasheet documents one dataset. | [Goods](https://research.google/pubs/goods-organizing-googles-datasets/) and [W3C DCAT](https://www.w3.org/TR/vocab-dcat-3/#Class:Catalog) |
| Fit a model when the data exceeds memory | Out-of-core learning arranges the computation around a limited working set. A file layout alone cannot make a fitting algorithm work under that limit. | [XGBoost external memory](https://xgboost.readthedocs.io/en/stable/tutorials/external_memory.html) and [out-of-core UMAP](https://proceedings.mlsys.org/paper_files/paper/2026/hash/0badcb4e95306df76a719409155e46e8-Abstract-Conference.html) |
| Decide whether transfer hurt a new task | Compare with a target-only baseline under comparable conditions. A disappointing score alone cannot identify negative transfer. | [Wang et al.](https://arxiv.org/abs/1811.09751) and [Zhang et al.](https://arxiv.org/abs/2009.00909) |
| Automate modeling decisions | Automated machine learning can search across algorithms and transformations. Use the narrower tag for parameter search when the estimator stays fixed. | [auto-sklearn](https://automl.github.io/auto-sklearn/master/) and [AutoML-Agent](https://proceedings.mlr.press/v267/trirat25a.html) |
| Reuse past trials | Prior scores can guide a new search. A recovery checkpoint continues an interrupted trial. | [Ram](https://proceedings.mlr.press/v188/ram22a.html) and [the tuning practice](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/mlcost04-bp10.html) |
| Return a prediction later | A caller can retrieve the result of one submitted job. The service may combine it with other requests internally. | [Ray Serve](https://docs.ray.io/en/latest/serve/asynchronous-inference.html) and [SageMaker](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html) |
| Choose the worker machine | Compare the memory, compute, and communication resources on each machine before estimating how many replicas the fleet needs. | [INFaaS](https://www.usenix.org/conference/atc21/presentation/romero) and [Inference Recommender](https://docs.aws.amazon.com/sagemaker/latest/dg/inference-recommender.html) |

## Where the vocabulary still falls short

Reviewers disagreed on whether broad policy questions fit a technical concept. For example, assigning expenditure to an owner does not specify how to enforce a budget. Choosing an explanation method leaves open how a team should judge whether its users can understand that explanation. The checklist records those distinctions as partial.

The research comparison also retains unresolved cases. Papers on rendering learned 3D scenes make specific contributions to sorting and rasterization. The [systems venue checklist](../coverage/systems-venues-2026.yml) keeps the missing judgments visible. A tag for generic accelerator architecture would hide the actual difficulty. A separate subject would need a defensible boundary between learned representations and general graphics.

## A separate check on edge computing

After freezing the proposed entries, we tested the definitions against the [EdgeSys 2026 accepted paper titles](https://edge-sys.github.io/2026/accepted_papers.html). A separate model turned each title into a question without seeing the vocabulary. Two other models classified the questions independently. The check used titles alone. It cannot establish coverage of the full papers. We kept this screen separate from the source counts for each concept.

For example, **performance interference** explains a slowdown when neural networks compete for a mobile chip. **Client sampling** names the selection of participants in federated training. It does not explain how correlations between device availability and local data can bias that selection. The latter question has a home under federated learning and still needs a more specific answer.
