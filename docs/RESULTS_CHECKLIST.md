# Before any number from this repo goes on a resume or in a paper

1. Every number comes from `hts_defer.eval.protocol.make_protocol` (time split, 4 sets, twins removed).
2. Report 10-digit accuracy on unpadded labels and on 8-digit-padded labels separately: padding 8-digit codes with "00" can credit guesses for codes that do not exist.
3. Report the candidate recall ceiling (how often the gold code is among the candidates at all) next to accuracy.
4. Tune the softmax temperature on `cal_temp` and the gate on `cal_gate`, never the same set.
5. Say the gate guarantee is empirically checked under a time split, and report test-side error among auto-filed items with its own Clopper-Pearson interval against alpha.
6. Use cluster-aware or at least multiple-threshold (0.5, 0.6, 0.8) near-duplicate reports; confidence intervals that treat rulings as independent are too narrow.
7. Training evidence must come from the same retriever class used at inference (the train lane used plain BM25).
8. Keep Claude spend under the cap: the cap is not thread-safe or persisted yet, so run baselines in a single thread from one process.
