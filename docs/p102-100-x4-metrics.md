# NVIDIA P102-100 x4 on PCIe Gen1 x4 — derived metrics

Companion to [`p102-100-x4.md`](p102-100-x4.md). The formulas are in
[METHOD section 5](../METHOD.md).

Source figures are in [`../results/p102-100-x4.jsonl`](../results/p102-100-x4.jsonl). Every value
below is the mean of four warm turns; cold is a single run. **All 12 cells are valid**, so no cell
is marked or excluded.

**P104-100 Gen1 x4 is put alongside** ([`p104-100-x4-metrics.md`](p104-100-x4-metrics.md)) — the
closest comparison in this repository: the same generation, the same link, a different card.

---

## 1. Session time and crossover

A session is one cold turn plus N warm turns.

| Configuration | P102-100 |
|---|---|
| layer / off / 4 cards | 80.4 + 41.4N s |
| layer / off / 2 cards | 107.5 + 39.4N s |
| tensor / off / 4 cards | 128.7 + **22.0N** s |
| tensor / off / 2 cards | 147.0 + 28.2N s |

| Crossover | N |
|---|---|
| tensor 4 > layer 4 | **2.50** |
| tensor 4 > layer 2 | **1.22** |
| tensor 2 > layer 2 | 3.52 |
| tensor 2 > layer 4 | 5.07 |

**Tensor four cards overtakes layer four cards after 2.5 warm turns** — three turns into a
conversation. Against layer two cards it takes 1.22 turns. The cold turn is where layer split
banks its lead (80.4 s against 128.7 s), and the 22.0 s warm turn spends it back at 19.4 s a turn.

Unlike 1080 Ti, **no crossover is negative here**: layer split genuinely wins the single-shot case
on this platform, because its cold prefill is 2.4x faster.

---

## 2. Tensor scaling efficiency

```
efficiency(N) = (tg_tensor(N) / tg_1) / N
```

`tg_1` is **derived, not measured** — the 13.1GB model does not fit on one 10GB card. The mean of
the three layer-split MTP-off cells (11.93 / 11.59 / 11.28) is used: **11.60 t/s**. METHOD section 5
permits this substitution and V100 confirmed the premise to within 1%.

| Cards | Decode t/s | Speedup vs tg_1 | Efficiency |
|---|---|---|---|
| 2 | 17.48 | 1.51x | **0.753** |
| 3 | 20.06 | 1.73x | 0.576 |
| 4 | 23.18 | 2.00x | **0.500** |

Marginal return per added card: 2->3 is +14.8%, 3->4 is +15.6%. Efficiency halves by four cards,
which on a Gen1 x4 link (about 0.8 GB/s each way, measured) is the expected shape.

---

## 3. MTP batch cost

```
steps          = n_predict - draft_n_accepted
cost per step  = predicted_ms(MTP) / steps
cost per token = predicted_ms(no MTP) / n_predict
cost multiple  = cost per step / cost per token
tokens/step    = n_predict / steps
break-even acc = (cost multiple - 1) / d,  d = draft_n / steps
```

| Cell | Cost multiple | Tokens/step | d | Break-even | Measured | Verdict |
|---|---|---|---|---|---|---|
| tensor-mtp-4 | 2.42 | 1.93 | 2.97 | 48% | 32% | loss |
| tensor-mtp-3 | 2.43 | 1.93 | 2.97 | 48% | 31% | loss |
| tensor-mtp-2 | 2.32 | 1.87 | 2.97 | 44% | 29% | loss |
| layer-mtp-4 | 2.16 | 1.86 | 2.97 | 39% | 29% | loss |
| layer-mtp-3 | 2.28 | 1.86 | 2.97 | 43% | 29% | loss |
| layer-mtp-2 | 2.20 | 1.86 | 2.97 | 41% | 29% | loss |

**Tokens per step is below the cost multiple in every cell, so MTP is a loss everywhere** — by
14-20% of decode speed. The gap between measured and break-even acceptance is 10-16 points.

The cost multiple is **higher under tensor parallelism** (2.32-2.43) than under layer split
(2.16-2.28): a speculative batch has to be agreed across all cards each step, and on a Gen1 x4
link that costs more.

---

## 4. Throttle aggregate

Per METHOD 1-8, thermal (`0x08|0x20|0x40`) and power (`0x04|0x80`) are counted separately and
GpuIdle `0x1` is excluded.

| Cards | Thermal % (range) | Power cap % (range) |
|---|---|---|
| 2 | 0.0-8.4 | **36.9-52.6** |
| 3 | 0.0 | 14.3-23.7 |
| 4 | 0.0 | **0.0-5.1** |

**Power cap falls monotonically as cards are added.** The same total work spread over more cards
keeps each card under the 180W limit. Peak temperature stayed at 75-84 C throughout and thermal
throttling appeared in exactly one cell.

This inverts the P104-100 picture, where thermal was the dominant limiter.
