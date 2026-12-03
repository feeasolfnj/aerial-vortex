# Synthetic test fixtures

- `full-z224-seed{0,42,20261022}.h5`: deterministic BG1/Z224
  full-encoder inputs and known answers, generated with py3gpp 0.6.0 and
  independently cross-checked using two CPU algorithms. The main test vector
  was also compared with the original Aerial encoder.
- `full-z224-negative.h5`: deliberately corrupted expected result; use only
  for verifying that the benchmark detects wrong outputs.
- The matching `full-z224-seed*.json` files preserve the original SHA-256
  and reference-generation metadata. Keep each JSON next to its HDF5 file;
  the full encoder fixture converter validates this metadata before use.
- `random-50rb.h5`: original Aerial-format test vector adapted for the
  deterministic synthetic symbol processing benchmark. It includes generated
  IQ, channel/noise and reference data, not captured radio/user traffic.

Original format/template and algorithm references are credited to NVIDIA Aerial.
The upstream Aerial license and attribution are retained at repository root.
