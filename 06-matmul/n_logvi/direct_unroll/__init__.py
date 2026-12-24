"""Matched direct-SIMT GEMM unroll control.

This is deliberately separate from ``controlled``: it answers one narrow
question—whether a requested K-loop unroll changes the generated code—without
changing any of the baseline kernels.
"""
