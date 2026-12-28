# NSGA-II against an exact LP

Regenerate with `python scripts/benchmark_lp.py`. Population 100, 150 generations.

*Gap* is how far below the exact answer NSGA-II lands. *Strategy gap* is the worst of the three chosen plans against the exact best profit at the same water. *HV ratio* compares Pareto-front hypervolume (1.0 is exact).

## Representative scenarios, 20 seeds each

| Scenario | Feasible | Best profit, min to max (₹) | Exact (₹) | Worst gap | Worst strategy gap | Worst HV ratio | Water of best plan (m³) | ms |
|---|---|---|---|---|---|---|---|---|
| Kharif, ample water | 20/20 | 300,664 to 300,664 | 300,664 | 0.00% | 1.74% | 0.9957 | 25,000 to 25,000 | 732 |
| Kharif, water 20,000 | 20/20 | 240,531 to 240,531 | 240,531 | 0.00% | 0.34% | 0.9963 | 20,000 to 20,000 | 710 |
| Kharif, water 2,000 | 20/20 | 24,053 to 24,053 | 24,053 | 0.00% | 0.00% | 0.9971 | 2,000 to 2,000 | 772 |
| Kharif, tight budget | 20/20 | 120,983 to 120,983 | 120,983 | 0.00% | 0.00% | 0.9963 | 10,060 to 10,060 | 736 |
| Rabi, ample water | 20/20 | 86,858 to 86,858 | 86,858 | 0.00% | 0.00% | 0.9957 | 20,000 to 20,000 | 917 |
| Rabi, water 2,000 | 20/20 | 8,686 to 8,686 | 8,686 | 0.00% | 0.00% | 0.9964 | 2,000 to 2,000 | 1054 |

## 200 random problems (2 to 12 crops, synthetic economics)

| Measure | Median | 95th percentile | Worst |
|---|---|---|---|
| Max-profit gap | 0.00% | 0.02% | 0.72% |
| Strategy gap | 0.00% | 1.34% | 3.57% |
| HV ratio (higher is better) | 0.9974 | 0.9958 | 0.9948 |

Feasible: 200/200. Total time including LP: 158 s.

NSGA-II does not beat the LP anywhere, and cannot on a linear problem. These figures show how much it gives up.
