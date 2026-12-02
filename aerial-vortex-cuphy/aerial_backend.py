"""Application-side backend selector. Select before importing CUDA-dependent pyAerial."""
import os

BACKEND=os.environ.get('AERIAL_BACKEND','vortex').lower()
if BACKEND=='vortex':
    from aerial_vortex import PdschTx,PuschRx
elif BACKEND=='cuda':
    # This branch requires the original NVIDIA environment and is NOT used by
    # the Vortex tests. Import lazily only when explicitly selected.
    from aerial.phy5g.pdsch.pdsch_tx import PdschTx
    from aerial.phy5g.pusch.pusch_rx import PuschRx
else:
    raise ValueError(f'unknown AERIAL_BACKEND={BACKEND}')
