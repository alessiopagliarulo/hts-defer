### Accuracy on the time-split test set (95% bootstrap CIs)

| System | n | Acc@2 | Acc@4 | Acc@6 | Acc@8 | Acc@10 | Recall ceiling @10 | $/1k items | p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25-vote | 400 | 63.2% [58.7%, 68.0%] | 41.5% [36.8%, 46.2%] | 28.5% [24.0%, 33.0%] | 20.8% [16.8%, 24.8%] | 16.0% [12.5%, 19.8%] | 30.8% | 0.00 | 0 |
| ATLAS (published, random split, not comparable) | - | - | - | 57.5% | - | 40.0% | - | - | - |

### 10-digit accuracy on test items with no near-duplicate in train

| System | MinHash < 0.5 | MinHash < 0.6 | MinHash < 0.8 |
|---|---|---|---|
| bm25-vote | 16.0% [12.8%, 19.5%] | 16.0% [12.5%, 19.8%] | 16.0% [12.5%, 19.8%] |

Intervals treat rulings as independent; product families make them somewhat too narrow. Paired p-values are not corrected for multiple comparisons.

### 10-digit accuracy by label type

| System | Unpadded gold | n | 8-digit gold padded with 00 | n |
|---|---|---|---|---|
| bm25-vote | 18.7% [14.4%, 23.1%] | 299 | 7.9% [3.0%, 13.9%] | 101 |

### Hand-off: accuracy of auto-filed items

Gate calibrated on cal_gate, checked on test. Guarantee is empirically checked under a time split (no formal bound). Achieved accuracy has a two-sided 95% Clopper-Pearson interval.

| System | Level | Target (1 - alpha) | Achieved [95% CI] | Auto-filed | n auto | Error CI below alpha |
|---|---|---|---|---|---|---|
| bm25-vote | 10 | 90.0% | - | 0.0% | 0 | no |
| bm25-vote | 10 | 95.0% | - | 0.0% | 0 | no |
| bm25-vote | 10 | 99.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 90.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 95.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 99.0% | - | 0.0% | 0 | no |
