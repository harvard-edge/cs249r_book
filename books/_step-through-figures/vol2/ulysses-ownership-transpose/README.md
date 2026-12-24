# What changes ownership in Ulysses AllToAll?

Source-art prototype for `vol2:fig-ulysses-ownership-transpose`. Static source and caption stay unchanged.

Original four tokens × four heads × four ranks; head dimension omitted. Ordinary multihead attention with compatible divisibility; no GQA replication. Every token–head pair appears exactly once.

Invariant: Bijection and inverse preserve all sixteen identities; movement is not communication latency.

Run `python3 books/_prototypes/vol1-web-animations/original-v2-ulysses-ownership-transpose/check.py` for actual-chapter fixtures and browser checks. Review screenshots are written only under `/tmp`.

## Frozen review assets

`players/vol2/ulysses-ownership-transpose.js`: `b3441af7601c154276ff5193b30e849bab2042b256dddf067d882edb9f986824`
`players/vol2/ulysses-ownership-transpose.css`: `beffd5f01674164816407b4038cda5b810f2269f001df2b930c8ba6de7fee0ac`
`entry.json`: `f5c8f8217cbd946a5574e73b7fb7d2fb2fe6f63af97d1e6f6e6a350da3a49535`
