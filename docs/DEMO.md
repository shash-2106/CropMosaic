# End-to-end demo

1. Start the app with a database ([DEPLOYMENT.md](DEPLOYMENT.md)).
2. In another terminal run `python scripts/demo.py`.

It registers a throwaway account, logs in, creates a farm, runs NSGA-II, reads the saved run back, runs a water-shortage scenario and prints the comparison.

The old page at `http://127.0.0.1:8000/` still works through the legacy endpoints.

## What to say about the results

- A plan is often a single crop. With linear profit and only land, water and money as limits, that is the correct optimum. It is not a rotation or diversification recommendation.
- Moong wins often because its support price is high and its water need is assumed low. Its yield is the shared "Minor Pulses" estimate.
- NSGA-II was checked against an exact solver ([BENCHMARK.md](BENCHMARK.md)). It matches; it does not beat it.
