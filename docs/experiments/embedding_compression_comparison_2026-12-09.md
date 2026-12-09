# Embedding comparison: 128-d vs 64-d and compression variants

- **Date:** 2026-12-09
- **Models:** 128-d at step 30 000, 64-d at step 16 000, 64-d final at
  step 63 603.
- **Database decision:** **64-d affine int8 at step 16 000** is selected for
  the position-search database (64 B/vector), with a raw-code ANN candidate
  pool (M=500) and decoded exact-cosine rerank. See
  [`../plan_position_search_database.md`](../plan_position_search_database.md).
- **Benchmark:** 6 022-position subset of the `patrickfrank1/chess-positions`
  retrieval benchmark, 1 169 strategic queries (7 themes), 1 000 self-queries,
  14 near-duplicate queries.
- **Column notes:**
  - `B/vec` is the compressed payload; codebook/scale overhead is separate and
    negligible at 1B rows.
  - `self-R@10` is the mean fraction of the float32 top-10 recovered.
  - `self top-1` is nearest-neighbour agreement; `top-10 exact` is the
    fraction of identical top-10 sets; `top-10 Jaccard` is the mean
    intersection-over-union.
  - `strategic MAP` is the mean average precision over balanced
    same-theme pools, with a 1 000-sample bootstrap CI.
  - `near MAP/R@1/R@10` use the 14 cross-puzzle near-duplicate queries and are
    noisy; they are shown for completeness, not for decisions.
- **Checkpoint caveat:** the final 64-d checkpoint improved validation loss,
  motif AUC, and material R², but **regressed on retrieval** (float32 MAP
  0.1751 vs 0.1885 at 16k). A retrieval-optimal checkpoint sweep is complete
  (below); 16k remains the best 64-d snapshot.

## Key takeaways

1. **128-d at 30k is the strongest full-precision retriever** (MAP 0.1914),
   followed by 64-d at 16k (0.1885) and 64-d final (0.1751).
2. **int8 at 1 B/dim is effectively lossless on every model**: ΔMAP ≈ 0,
   top-10 Jaccard 0.966–0.979, exact top-10 0.82–0.88. This is the storage
   recommendation: 128 B/vector for 128-d, 64 B for 64-d.
3. **int4 at 0.5 B/dim keeps MAP within noise** (ΔMAP −0.001 to −0.003) but
   drops top-10 Jaccard to 0.69–0.75 and exact top-10 to 0.06–0.12.
4. **PQ32 is the best sub-int8 option**: 32 B/vector, top-10 Jaccard 0.77 on
   64-d (but only 0.52 on 128-d). Binary at 8–16 B is not competitive for the
   final ranking.
5. **PCA preserves theme MAP but not the neighbourhood**: `pca32-int8` at
   32 B has MAP 0.173–0.192 but Jaccard 0.29–0.37.

### Checkpoint sweep (64-d)

The retrieval-optimal checkpoint sweep is complete. Each point is the float32
strategic MAP on the same benchmark; 16k is the selected checkpoint from the
main run, not a re-run in the sweep.

| step | strategic MAP | 95% CI |
|---:|---:|---|
| 14 000 | 0.1858 | [0.1781, 0.1926] |
| **16 000** | **0.1885** | [0.1812, 0.1951] |
| 18 000 | 0.1862 | [0.1791, 0.1931] |
| 20 000 | 0.1844 | [0.1770, 0.1908] |
| 22 000 | 0.1857 | [0.1784, 0.1922] |
| 24 000 | 0.1830 | [0.1760, 0.1896] |
| 26 000 | 0.1753 | [0.1685, 0.1817] |
| 28 000 | 0.1759 | [0.1692, 0.1821] |
| 32 000 | 0.1750 | [0.1686, 0.1812] |
| 36 000 | 0.1754 | [0.1690, 0.1817] |
| 40 000 | 0.1758 | [0.1693, 0.1824] |
| 48 000 | 0.1718 | [0.1651, 0.1781] |
| 56 000 | 0.1737 | [0.1670, 0.1801] |

- **No checkpoint in the 14k–56k sweep beats 16k.** The 14k–24k points are
  close (CIs overlap), but 16k is the best point estimate.
- There is a **retrieval breakpoint between 24k and 26k**: MAP drops from
  ~0.183 to ~0.175 and stays there. The final 63.6k checkpoint (0.1751) sits on
  that plateau.
- Training metrics move the other way: the final checkpoint has better val loss,
  motif AUC, and material R². **Do not select the 64-d checkpoint by val loss;
  use retrieval MAP.**
- 128-d at 30k remains the quality fallback (0.1914), only ~0.003 MAP above
  64-d 16k but twice the storage.

### Storage and neighbour fidelity

| model | codec | B/vec | mean cos | RMSE | self-R@10 | self top-1 | top-10 exact | top-10 Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128d-30k | `fp32` | 512 | 1.0000 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 128d-30k | `fp16` | 256 | 1.0000 | 0.0000 | 1.000 | 1.000 | 0.996 | 0.999 |
| 128d-30k | `int8-affine` | 128 | 1.0000 | 0.0007 | 0.988 | 0.988 | 0.883 | 0.979 |
| 128d-30k | `int8-global` | 128 | 0.9999 | 0.0009 | 0.982 | 0.982 | 0.823 | 0.968 |
| 128d-30k | `int4-affine` | 64 | 0.9937 | 0.0100 | 0.851 | 0.867 | 0.115 | 0.751 |
| 128d-30k | `pq32` | 32 | 0.9678 | 0.0224 | 0.671 | 0.748 | 0.008 | 0.519 |
| 128d-30k | `pq16` | 16 | 0.8934 | 0.0408 | 0.405 | 0.549 | 0.000 | 0.268 |
| 128d-30k | `binary-itq` | 16 | 0.7007 | 0.0684 | 0.345 | 0.531 | 0.001 | 0.219 |
| 128d-30k | `pca64-int8` | 64 | 0.9255 | 0.0341 | 0.693 | 0.734 | 0.014 | 0.546 |
| 128d-30k | `pca32-int8` | 32 | 0.8224 | 0.0527 | 0.435 | 0.544 | 0.000 | 0.291 |
| 64d-16k | `fp32` | 256 | 1.0000 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 64d-16k | `fp16` | 128 | 1.0000 | 0.0000 | 1.000 | 1.000 | 0.999 | 1.000 |
| 64d-16k | `int8-affine` | 64 | 1.0000 | 0.0010 | 0.986 | 0.986 | 0.861 | 0.975 |
| 64d-16k | `int8-global` | 64 | 1.0000 | 0.0012 | 0.980 | 0.993 | 0.800 | 0.963 |
| 64d-16k | `int4-affine` | 32 | 0.9935 | 0.0143 | 0.816 | 0.838 | 0.063 | 0.700 |
| 64d-16k | `pq32` | 32 | 0.9966 | 0.0103 | 0.866 | 0.886 | 0.147 | 0.774 |
| 64d-16k | `pq16` | 16 | 0.9666 | 0.0323 | 0.607 | 0.684 | 0.004 | 0.451 |
| 64d-16k | `binary-itq` | 8 | 0.7161 | 0.0942 | 0.263 | 0.479 | 0.000 | 0.159 |
| 64d-16k | `pca32-int8` | 32 | 0.8867 | 0.0595 | 0.531 | 0.621 | 0.000 | 0.377 |
| 64d-63.6k | `fp32` | 256 | 1.0000 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 64d-63.6k | `fp16` | 128 | 1.0000 | 0.0000 | 0.999 | 0.999 | 0.993 | 0.999 |
| 64d-63.6k | `int8-affine` | 64 | 1.0000 | 0.0010 | 0.987 | 0.987 | 0.868 | 0.976 |
| 64d-63.6k | `int8-global` | 64 | 1.0000 | 0.0012 | 0.982 | 0.981 | 0.817 | 0.966 |
| 64d-63.6k | `int4-affine` | 32 | 0.9936 | 0.0142 | 0.808 | 0.828 | 0.057 | 0.690 |
| 64d-63.6k | `pq32` | 32 | 0.9967 | 0.0102 | 0.863 | 0.880 | 0.140 | 0.770 |
| 64d-63.6k | `pq16` | 16 | 0.9671 | 0.0320 | 0.609 | 0.676 | 0.001 | 0.452 |
| 64d-63.6k | `binary-itq` | 8 | 0.7100 | 0.0952 | 0.260 | 0.456 | 0.000 | 0.159 |
| 64d-63.6k | `pca32-int8` | 32 | 0.8873 | 0.0594 | 0.522 | 0.620 | 0.000 | 0.370 |

### Theme retrieval and near-duplicate retrieval

| model | codec | strategic MAP [95% CI] | nDCG@10 | R@10 | top-1 | near MAP | near R@1 | near R@10 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 128d-30k | `fp32` | 0.1914 [0.1844, 0.1979] | 0.1973 | 0.816 | 0.264 | 0.815 | 0.786 | 0.857 |
| 128d-30k | `fp16` | 0.1914 [0.1844, 0.1979] | 0.1973 | 0.816 | 0.264 | 0.815 | 0.786 | 0.857 |
| 128d-30k | `int8-affine` | 0.1914 [0.1844, 0.1979] | 0.1969 | 0.818 | 0.264 | 0.815 | 0.786 | 0.857 |
| 128d-30k | `int8-global` | 0.1914 [0.1843, 0.1979] | 0.1970 | 0.814 | 0.263 | 0.815 | 0.786 | 0.857 |
| 128d-30k | `int4-affine` | 0.1906 [0.1837, 0.1971] | 0.1962 | 0.810 | 0.269 | 0.779 | 0.714 | 0.857 |
| 128d-30k | `pq32` | 0.1864 [0.1795, 0.1925] | 0.1916 | 0.814 | 0.264 | 0.783 | 0.714 | 0.857 |
| 128d-30k | `pq16` | 0.1816 [0.1749, 0.1877] | 0.1862 | 0.790 | 0.234 | 0.756 | 0.714 | 0.786 |
| 128d-30k | `binary-itq` | 0.1629 [0.1557, 0.1691] | 0.1687 | 0.741 | 0.226 | 0.779 | 0.714 | 0.857 |
| 128d-30k | `pca64-int8` | 0.1916 [0.1848, 0.1980] | 0.1966 | 0.808 | 0.253 | 0.789 | 0.714 | 0.857 |
| 128d-30k | `pca32-int8` | 0.1903 [0.1834, 0.1967] | 0.1980 | 0.792 | 0.267 | 0.775 | 0.714 | 0.857 |
| 64d-16k | `fp32` | 0.1885 [0.1812, 0.1951] | 0.1923 | 0.807 | 0.247 | 0.809 | 0.786 | 0.857 |
| 64d-16k | `fp16` | 0.1885 [0.1812, 0.1951] | 0.1924 | 0.807 | 0.247 | 0.809 | 0.786 | 0.857 |
| 64d-16k | `int8-affine` | 0.1884 [0.1811, 0.1950] | 0.1920 | 0.806 | 0.246 | 0.809 | 0.786 | 0.857 |
| 64d-16k | `int8-global` | 0.1885 [0.1812, 0.1949] | 0.1920 | 0.807 | 0.247 | 0.810 | 0.786 | 0.857 |
| 64d-16k | `int4-affine` | 0.1855 [0.1782, 0.1923] | 0.1881 | 0.795 | 0.236 | 0.779 | 0.714 | 0.857 |
| 64d-16k | `pq32` | 0.1872 [0.1802, 0.1938] | 0.1892 | 0.800 | 0.241 | 0.810 | 0.786 | 0.857 |
| 64d-16k | `pq16` | 0.1793 [0.1724, 0.1858] | 0.1824 | 0.788 | 0.236 | 0.780 | 0.714 | 0.857 |
| 64d-16k | `binary-itq` | 0.1399 [0.1341, 0.1459] | 0.1444 | 0.708 | 0.181 | 0.678 | 0.643 | 0.786 |
| 64d-16k | `pca32-int8` | 0.1919 [0.1843, 0.1991] | 0.1945 | 0.790 | 0.255 | 0.692 | 0.571 | 0.857 |
| 64d-63.6k | `fp32` | 0.1751 [0.1684, 0.1816] | 0.1794 | 0.796 | 0.244 | 0.810 | 0.786 | 0.857 |
| 64d-63.6k | `fp16` | 0.1751 [0.1684, 0.1816] | 0.1795 | 0.796 | 0.244 | 0.810 | 0.786 | 0.857 |
| 64d-63.6k | `int8-affine` | 0.1753 [0.1686, 0.1817] | 0.1797 | 0.796 | 0.245 | 0.811 | 0.786 | 0.857 |
| 64d-63.6k | `int8-global` | 0.1751 [0.1685, 0.1814] | 0.1793 | 0.797 | 0.242 | 0.810 | 0.786 | 0.857 |
| 64d-63.6k | `int4-affine` | 0.1724 [0.1657, 0.1787] | 0.1769 | 0.802 | 0.242 | 0.810 | 0.786 | 0.857 |
| 64d-63.6k | `pq32` | 0.1745 [0.1678, 0.1809] | 0.1782 | 0.796 | 0.240 | 0.818 | 0.786 | 0.857 |
| 64d-63.6k | `pq16` | 0.1713 [0.1648, 0.1776] | 0.1775 | 0.790 | 0.242 | 0.782 | 0.714 | 0.929 |
| 64d-63.6k | `binary-itq` | 0.1292 [0.1237, 0.1345] | 0.1364 | 0.696 | 0.174 | 0.742 | 0.643 | 0.857 |
| 64d-63.6k | `pca32-int8` | 0.1732 [0.1667, 0.1796] | 0.1747 | 0.776 | 0.228 | 0.776 | 0.714 | 0.857 |

### Per-theme MAP (float32 / int8 / int4 / binary)

| model | codec | bishopEndgame | knightEndgame | pawnEndgame | promotion | queenRookEndgame | rookEndgame | zugzwang |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128d-30k | `fp32` | 0.1652 | 0.1925 | 0.2974 | 0.1229 | 0.1007 | 0.1425 | 0.2209 |
| 128d-30k | `int8-affine` | 0.1651 | 0.1923 | 0.2974 | 0.1227 | 0.1002 | 0.1424 | 0.2209 |
| 128d-30k | `int4-affine` | 0.1628 | 0.1969 | 0.2972 | 0.1220 | 0.1005 | 0.1405 | 0.2200 |
| 128d-30k | `binary-itq` | 0.1478 | 0.1619 | 0.2635 | 0.1025 | 0.0594 | 0.1077 | 0.2112 |
| 64d-16k | `fp32` | 0.1561 | 0.1719 | 0.3008 | 0.1232 | 0.0858 | 0.1371 | 0.2184 |
| 64d-16k | `int8-affine` | 0.1553 | 0.1722 | 0.3007 | 0.1232 | 0.0855 | 0.1370 | 0.2184 |
| 64d-16k | `int4-affine` | 0.1496 | 0.1736 | 0.2954 | 0.1226 | 0.0844 | 0.1344 | 0.2165 |
| 64d-16k | `binary-itq` | 0.1389 | 0.1202 | 0.2303 | 0.0863 | 0.0555 | 0.0858 | 0.1913 |
| 64d-63.6k | `fp32` | 0.1412 | 0.1922 | 0.2572 | 0.1240 | 0.1052 | 0.1349 | 0.2054 |
| 64d-63.6k | `int8-affine` | 0.1417 | 0.1925 | 0.2572 | 0.1241 | 0.1051 | 0.1354 | 0.2053 |
| 64d-63.6k | `int4-affine` | 0.1382 | 0.1888 | 0.2517 | 0.1228 | 0.1009 | 0.1342 | 0.2029 |
| 64d-63.6k | `binary-itq` | 0.1189 | 0.1487 | 0.1942 | 0.0866 | 0.0788 | 0.0859 | 0.1768 |
