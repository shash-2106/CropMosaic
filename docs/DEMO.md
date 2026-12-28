# End-to-end demo

1. Start the app with a database ([DEPLOYMENT.md](DEPLOYMENT.md)).
2. In another terminal run `python scripts/demo.py`.

It registers a throwaway account, logs in, creates a farm, runs NSGA-II, reads the saved run back, runs a water-shortage scenario and prints the comparison.

The old page at `http://127.0.0.1:8000/` still works through the legacy endpoints.

## What to say about the results

- A plan is often a single crop. With linear profit and only land, water and money as limits, that is the correct optimum. It is not a rotation or diversification recommendation.
- The demo farm (Tumkur) is planned on its district median yields. Its cotton median (408 kg/ha) is used rather than the average (724), which one suspect 2016 record inflates.
- A farm without a district or state uses the model, and often gets moong: high support price, low assumed water need, and a shared "Minor Pulses" yield.
- NSGA-II was checked against an exact solver ([BENCHMARK.md](BENCHMARK.md)). It matches; it does not beat it.
