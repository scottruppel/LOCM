
FlyWire connectome data (LOCM)

1. Codex (codex.flywire.ai): Use "Download Data" to export connectivity.
   FAFB v783: ~139K neurons, ~3.7M connections.

2. Format for LOCM:
   - Option A: CSV/TSV with columns: pre_synaptic, post_synaptic, weight [, neurotransmitter]
   - Option B: .npz with 'row', 'col', 'data' (COO) and optional 'neuron_ids'

3. Place file(s) in this directory, then run:
   python scripts/precompute_spectrum.py
