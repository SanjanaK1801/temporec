## MovieLens-1M reproduction (leave-one-out, full ranking)

| Model | Seeds | HR@10 | NDCG@10 | Paper HR / NDCG | RecTools HR / NDCG |
|---|---|---|---|---|---|
| SASRec | 3 | 0.2868 ± 0.0087 | 0.1621 ± 0.0042 | 0.2853 / 0.1603 | 0.2877 / 0.1622 |
| BERT4Rec | 3 | 0.2263 ± 0.0102 | 0.1218 ± 0.0059 | – | – |
| HSTU | 3 | 0.3253 ± 0.0111 | 0.1875 ± 0.0086 | 0.3097 / 0.1720 | 0.3226 / 0.1880 |
| HSTU-large (8 blocks) | 3 | 0.3591 ± 0.0036 | 0.2122 ± 0.0024 | 0.3294 / 0.1893 | 0.3642 / 0.2164 |
| HSTU, no time attention | 3 | 0.3033 ± 0.0016 | 0.1722 ± 0.0021 | – | – |
| HSTU + genre feature | 3 | 0.3216 ± 0.0130 | 0.1857 ± 0.0103 | – | – |

## Last.fm 1K next-track prediction (62,733 test listens)

| Model | Seeds | HR@10 | NDCG@10 | HR@10 replays | HR@10 new |
|---|---|---|---|---|---|
| Most popular | – | 0.0012 | 0.0007 | 0.0015 | 0.0005 |
| Recently played | – | 0.1101 | 0.0683 | 0.1450 | 0.0000 |
| Frequency + recency (tuned) | – | 0.1180 | 0.0695 | 0.1555 | 0.0000 |
| SASRec | 3 | 0.1776 ± 0.0022 | 0.0895 ± 0.0011 | 0.2001 | 0.1066 |
| HSTU | 3 | 0.2084 ± 0.0042 | 0.1075 ± 0.0027 | 0.2327 | 0.1319 |
| HSTU, no time attention | 3 | 0.2008 ± 0.0056 | 0.1042 ± 0.0038 | 0.2263 | 0.1204 |
| HSTU + artist feature | 1 | 0.1950 | 0.0967 | 0.2208 | 0.1134 |
| TempoRec v1 (time features + gate in HSTU) | 3 | 0.1928 ± 0.0048 | 0.0974 ± 0.0019 | 0.2340 | 0.0629 |
| TempoRec v2 (HSTU + switched history bonus) | 3 | 0.2318 ± 0.0031 | – | 0.2582 | 0.1484 |

## TempoRec v2 on each HSTU seed (HR@10; intervals from 2,000 listener bootstrap resamples)

| HSTU checkpoint | HSTU | Bonus, no switch | TempoRec v2 | Perfect switch | v2 − HSTU [95% CI] | Switch alone [95% CI] |
|---|---|---|---|---|---|---|
| hstu_s0 | 0.2130 | 0.2287 | 0.2349 | 0.2501 | +0.0219 [+0.0189, +0.0252] | +0.0062 [+0.0043, +0.0081] |
| hstu_s1 | 0.2077 | 0.2182 | 0.2287 | 0.2451 | +0.0210 [+0.0179, +0.0242] | +0.0106 [+0.0085, +0.0126] |
| hstu_s2 | 0.2046 | 0.2213 | 0.2316 | 0.2436 | +0.0270 [+0.0227, +0.0315] | +0.0103 [+0.0077, +0.0131] |

## TempoRec v1 components on Last.fm 1K

| Model (seed 0 unless stated) | Seeds | HR@10 | NDCG@10 | HR@10 replays | HR@10 new |
|---|---|---|---|---|---|
| HSTU + artist + time features | 1 | 0.1975 | 0.0964 | 0.2221 | 0.1199 |
| HSTU + artist + gate | 1 | 0.1959 | 0.0984 | 0.2368 | 0.0670 |
| HSTU + artist + time features + gate | 3 | 0.1928 ± 0.0048 | 0.0974 ± 0.0019 | 0.2340 | 0.0629 |
| HSTU + time features | 1 | 0.1992 | 0.1025 | 0.2237 | 0.1220 |
| HSTU + gate | 1 | 0.2001 | 0.1013 | 0.2420 | 0.0680 |
