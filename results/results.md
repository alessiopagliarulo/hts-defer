### Accuracy on the time-split test set (95% bootstrap CIs)

| System | n | Acc@2 | Acc@4 | Acc@6 | Acc@8 | Acc@10 | Recall ceiling @10 | $/1k items | p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25-vote | 400 | 63.2% [58.7%, 68.0%] | 41.5% [36.8%, 46.2%] | 28.5% [24.0%, 33.0%] | 20.8% [16.8%, 24.8%] | 16.0% [12.5%, 19.8%] | 30.8% | 0.00 | 0 |
| ATLAS (published, random split, not comparable) | - | - | - | 57.5% | - | 40.0% | - | - | - |

Acc@k: the top-ranked code is right on its first k digits. Recall ceiling @10: the gold code is among the candidates at all. $/1k items and p50 ms: inference cost and median latency.

### 10-digit accuracy on test items with no near-duplicate in train

| System | MinHash < 0.5 | MinHash < 0.6 | MinHash < 0.8 |
|---|---|---|---|
| bm25-vote | 16.0% [12.8%, 19.5%], n=399 | 16.0% [12.5%, 19.8%], n=400 | 16.0% [12.5%, 19.8%], n=400 |

A column equal to the full test set means no test item had a near-duplicate at that threshold. Intervals treat rulings as independent; product families make them somewhat too narrow. Paired p-values are not corrected for multiple comparisons.

### 10-digit accuracy by label type

| System | Unpadded gold | n | 8-digit gold padded with 00 | n |
|---|---|---|---|---|
| bm25-vote | 18.7% [14.4%, 23.1%] | 299 | 7.9% [3.0%, 13.9%] | 101 |

### Accuracy by whether the gold code is in the current schedule

Gold codes are checked against the current USITC schedule (scripts/gold_validity.py). A retired gold code can still be the right answer for its ruling date: the code may have been renumbered after the ruling, so a miss here may be label drift rather than a model error. Intervals are exact two-sided 95% Clopper-Pearson, since several cells are small or 0/n.

| System | Gold code | n | Acc@10 | Acc@8 |
|---|---|---|---|---|
| bm25-vote | Valid at 10 digits | 297 | 21.2% [16.7%, 26.3%] | 25.9% [21.0%, 31.3%] |
| bm25-vote | 8-digit gold padded with 00, 8-digit line valid | 30 | 3.3% [0.1%, 17.2%] | 10.0% [2.1%, 26.5%] |
| bm25-vote | Retired at 10 digits, 8-digit line valid | 19 | 0.0% [0.0%, 17.6%] | 15.8% [3.4%, 39.6%] |
| bm25-vote | Retired at 8 digits | 54 | 0.0% [0.0%, 6.6%] | 0.0% [0.0%, 6.6%] |

### Hand-off: accuracy of auto-filed items

Gate calibrated on cal_gate, checked on test. The accuracy target is empirically checked under a time split (no formal bound). Achieved accuracy has a two-sided 95% Clopper-Pearson interval.

| System | Level | Target (1 - alpha) | Achieved [95% CI] | Auto-filed | n auto | Test error under target? (upper end of two-sided 95% CP) |
|---|---|---|---|---|---|---|
| bm25-vote | 10 | 90.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 10 | 95.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 10 | 99.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 90.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 95.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 99.0% | - | 0.0% | 0 | n/a |

### Hierarchical hand-off: back off 10 > 8 > 6 > 4 digits

Each item is auto-filed at the deepest level whose gate passes; otherwise it goes to a broker. Each level's gate is calibrated on cal_gate items that deeper levels did not file. An item filed at L digits counts as correct when its L-digit prefix is right, so the blended accuracy mixes granularities. Each level is tested at delta = 0.05 on its own: all four hold together with probability at least 0.80 (no correction).

| System | Target | Achieved [95% CI] | Auto-filed | Auto-filed by level | Accuracy by level | Deferred |
|---|---|---|---|---|---|---|
| bm25-vote | 90.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |
| bm25-vote | 95.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |
| bm25-vote | 99.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |

### Cost per 1,000 items: bm25-vote

A wrong auto-filed code costs $500 (assumption, not a sourced figure); a broker review costs $15 (Clearit's published fee per additional HTS classification). Sources: README, Cost model. Thresholds are picked on cal_gate, costs are measured on the 400 test items.

| Option | Wrong auto-filed / 1k | Sent to broker / 1k | Expected cost / 1k |
|---|---|---|---|
| defer everything (cheapest, tied with 7 others) | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 90.0% | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 95.0% | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 99.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 90.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 95.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 99.0% | 0.0 | 1000.0 | $15,000 |
| cost-optimal 10-digit threshold (picked on cal_gate) | 0.0 | 1000.0 | $15,000 |

Sensitivity (bm25-vote): cost-optimal 10-digit threshold for each cost pair, picked on cal_gate, costed on test. A saving counts only when its 95% bootstrap CI is below zero. The 9 cost pairs are not corrected for multiple comparisons, and the bootstrap resamples test items only, holding the cal_gate threshold fixed. These thresholds minimise cost with no error target, so they can auto-file items the risk-controlled gate above refuses.

| Cost of a wrong code | Cost of a review | Auto-filed | Expected cost / 1k | Defer everything / 1k | Difference [95% CI] | Saves (CI below 0) |
|---|---|---|---|---|---|---|
| $100 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $100 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $100 | $75 | 19.2% | $71,562 | $75,000 | -$3,438 [-$5,812, -$1,248] | yes |
| $500 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $500 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $500 | $75 | 0.0% | $75,000 | $75,000 | +$0 [+$0, +$0] | no |
| $2,500 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $2,500 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $2,500 | $75 | 0.0% | $75,000 | $75,000 | +$0 [+$0, +$0] | no |
