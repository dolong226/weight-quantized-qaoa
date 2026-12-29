"""Weight quantization + Hamming-weight phasing for weighted QAOA phase separators.

Modules
-------
instances     problem instances, spin enumeration, energies
quantize      Q_b (sign + b-bit magnitude) and the comparison quantizers
qaoa          statevector QAOA, L-BFGS-B optimizer with INTERP initialization
resources     rotation / Toffoli / ancilla / T-count formulas for every construction
circuits      reversible gate-level simulation used to verify the constructions
"""
