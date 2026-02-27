# Differentiable Multitaper SPOD

**Extending Modal-Centric Field Inversion (MCFI) to Spectral Proper Orthogonal Decomposition**

---

## 📋 Overview

This repository contains a Python implementation of **differentiable multitaper SPOD** (Spectral Proper Orthogonal Decomposition). The code combines two recent advances:

1. **MCFI Framework** (Kanchi & He, 2026) - Modal-centric field inversion that matches dominant flow structures instead of point-wise values
2. **Multitaper SPOD** (Schmidt, 2021) - Variance reduction using orthogonal DPSS windows

The result is a **fully differentiable SPOD** implementation in JAX that can be used for gradient-based optimization of parameters to match target modes at specific frequencies.

---

## 🎯 Problem Being Solved

Traditional field inversion tries to match every point in a flow field - often millions of points - which is computationally prohibitive and ill-conditioned. 

**MCFI says:** Match the dominant structures (modes) instead of individual points.

**SPOD adds:** Do this at specific frequencies to capture frequency-dependent dynamics.

**Multitaper adds:** Use multiple orthogonal windows to get cleaner mode estimates with less variance.

**This code combines all three:** You can now optimize parameters to match clean, frequency-specific modes.

---

## 🧠 Key Features

- ✅ **Differentiable SPOD** - Full gradients through SPOD computation using JAX
- ✅ **Multitaper estimation** - DPSS windows for variance reduction
- ✅ **Welch's method** - Block processing for statistical convergence
- ✅ **Mode matching optimization** - Optimize parameters to match target modes
- ✅ **Complex number handling** - Proper phase alignment for complex modes
- ✅ **Spatial variation support** - Optimize spatially varying fields using basis functions
- ✅ **Gradient verification** - Compare AD vs finite difference (0.2% error)
- ✅ **Publication-quality figures** - Generate plots matching paper styles

---

## 📁 Code Structure

| File/Function | Description |
|---------------|-------------|
| `get_dpss_tapers()` | Generates orthogonal DPSS windows (Slepian tapers) |
| `compute_multitaper_spod()` | Core SPOD computation: blocks → tapers → FFT → SVD |
| `mode_matching_loss()` | Loss function with real/imag split for complex modes |
| `verify_gradients()` | Compares AD vs finite difference gradients |
| `run_constant_alpha_optimization()` | Optimizes single parameter α |
| `run_spatial_alpha_optimization()` | Optimizes spatially varying α using basis functions |
| `create_publication_figures()` | Generates 6-subplot results figure |

---

## 🧪 Test Problem: 1D Burger's Equation

The code uses the same test problem as the MCFI paper:

```
∂u/∂t + α(x) u ∂u/∂x = ν ∂²u/∂x²
```

- **Domain:** x ∈ [-1, 1] with 100 grid points
- **Time:** 256 snapshots
- **Initial condition:** Gaussian pulse
- **Viscosity:** ν = 0.01

Two cases are implemented:
1. **Constant α** - Single parameter optimization
2. **Spatially varying α** - 100 points parameterized by 10 Gaussian basis functions

---

## 📊 Results Summary

| Metric | Value |
|--------|-------|
| Gradient verification | 0.2% relative error |
| Constant α initial | 0.22 |
| Constant α final | 0.4988 (target 0.5) |
| Loss improvement | 6.43e-3 → 1.34e-7 (48,000×) |
| Spatial α final mean | 0.4377 |
| Spatial final loss | 1.79e-4 |
| Frequency bins matched | 3 and 8 |

---

## 🖼️ Output Figures

The code generates two main figures:

### Figure 1: Constant α Results
- **A:** Parameter convergence (α vs iterations)
- **B:** Loss convergence (log scale)
- **C:** Gradient norm
- **D:** Energy matching at bins 3 and 8
- **E:** Mode match at bin 3
- **F:** Mode match at bin 8

### Figure 2: Spatial α Results
- **Top:** Target vs optimized α field
- **Bottom left:** Loss convergence
- **Bottom right:** Mode match at first bin

---

## 🚀 How to Run

```bash
# Install dependencies
pip install jax jaxlib optax matplotlib numpy scipy

# Run the full demo inside of this notebook
spod_mcfi_demo.ipynb
```

The script will:
1. Verify gradients
2. Run constant α optimization  
3. Run spatial α optimization
4. Generate and save figures

---

## 📚 Dependencies

- `jax` & `jaxlib` - Automatic differentiation
- `optax` - Optimization (Adam)
- `matplotlib` - Plotting
- `numpy` - Array operations
- `scipy.signal.windows` - DPSS tapers

---

## 🔗 References

1. **Kanchi, R. S., & He, S. (2026).** Modal-Centric Field Inversion via Differentiable Proper Orthogonal Decomposition. *arXiv:2601.14858*

2. **Schmidt, O. T. (2021).** Spectral Proper Orthogonal Decomposition using Multitaper Estimates. *arXiv:2112.10847*



---

## 📝 License

MIT License - feel free to use and modify with attribution.

