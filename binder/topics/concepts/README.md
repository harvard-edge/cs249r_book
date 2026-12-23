# Concepts

Every chapter has a `*_concepts.yml` file, its concept map. It lists the concepts the chapter
owns, with one claim for each, and the concepts it previews or touches that belong to
another chapter. Each concept has one owner in a volume.

| Run with | File | Rule |
|---|---|---|
| `check structure --scope concept-maps` | `maps.py` | Maps are complete, and agree with their chapters and each other |
| `check structure --scope concept-order` | `order.py` | No concept is used before the chapter that owns it (opt-in) |

Both are `structure` scopes. `binder/cli/core/concept_maps.py` reads the files, and also
writes the page that `binder info concept-map` prints. A map's learner graph is loaded by
the taxonomy package, `mlsys_taxonomy`, which checks it against the shared vocabulary.
