# XPS DeCharge: Scientific & Mathematical Manual

## 1. Physical Basis of Differential Charging in XPS

In X-ray Photoelectron Spectroscopy (XPS), the measured kinetic energy $E_K$ of a photoelectron is related to its core-level binding energy $E_B$ by:

$$E_B = h\nu - E_K - \phi_{\text{spec}}$$

where $h\nu$ is the monochromatic X-ray photon energy (e.g., $1486.68\text{ eV}$ for Al K$\alpha$) and $\phi_{\text{spec}}$ is the spectrometer work function. In CasaXPS VAMAS files, a global energy calibration offset $\Delta_{\text{cal}} = A - M$ (from `Calib M = <M> A = <A> BE ADD`) may also be applied:

$$E_{B,\text{cal}} = (h\nu - E_K) + \Delta_{\text{cal}}$$

### 1.1 Origin of Differential Charging
On insulating or heterogeneous catalysts (such as metal nanoparticles supported on $\text{TiO}_2$), photoemission leaves behind positive core holes. Even with a low-energy electron flood gun active, different surface domains (or poorly grounded particles) can stabilize at different local surface potentials $V_s(\mathbf{r})$. A local potential shift $\delta V_s$ shifts the kinetic energy of *all* photoelectrons emitted from that domain by $-e\,\delta V_s$, producing an apparent binding energy shift $\Delta = +e\,\delta V_s$:

- **$\Delta > 0$ (higher BE)**: local positive charging (insufficient neutralization).
- **$\Delta < 0$ (lower BE)**: local over-compensation by the flood gun (observed in `2NiPd TiO2 Fresh`, where a secondary population appears at $\Delta \approx -1.8\text{ to }-1.9\text{ eV}$ relative to the uncharged `2AuPd TiO2 Fresh` reference).

### 1.2 Core Physical Assumption: Element-Independent Shift Magnitude
Because $V_s(\mathbf{r})$ is an electrostatic potential at the sample surface, **every core level (Ti 2p, O 1s, C 1s, survey) experiences the same shift magnitude $\Delta$**. However, the *fraction* $f_r$ of signal originating from the charged domain may be:
1. **Globally shared** across all regions (homogeneous surface), or
2. **Region-specific** (e.g., adventitious carbon C 1s having higher relative coverage on the charged patch than bulk $\text{TiO}_2$), while $\Delta$ remains locked.

---

## 2. Forward Model: The Differential Charging Operator

Let $Y_{\text{true}}(E)$ denote the true, uncharged spectrum and $Y_{\text{chg}}(E)$ the measured spectrum distorted by differential charging. Under a charging distribution (kernel) $K(\Delta)$ with $\int K(\Delta)\,d\Delta = 1$ and $K(\Delta) \ge 0$:

$$Y_{\text{chg}}(E) = \int K(\Delta)\, Y_{\text{true}}(E - \Delta)\,d\Delta + b$$

where $b$ is a constant baseline offset. For a discrete $M$-component charging model with shifts $\{\Delta_k\}_{k=1}^M$ and normalized weights $\{w_k\}_{k=1}^M$ ($\sum_k w_k = 1$, $w_k \ge 0$):

$$Y_{\text{chg}}(E) = \sum_{k=1}^{M} w_k\, Y_{\text{true}}(E - \Delta_k) + b$$

### 2.1 Matrix Discretization (`build_convolution_matrix`)
On a uniform ascending binding energy grid $E_0, E_1, \dots, E_{N-1}$ with step $\delta E = E_{i+1} - E_i > 0$, each shift $\Delta_k$ corresponds to a fractional index shift $s_k = \Delta_k / \delta E$. Using piecewise-linear interpolation between adjacent grid indices $i_0 = \lfloor i - s_k \rfloor$ and $i_1 = i_0 + 1$ with fraction $\alpha = (i - s_k) - i_0 \in [0, 1)$ (clamped at boundaries $[0, N-1]$):

$$(\mathbf{M}\mathbf{x})_i = \sum_{k=1}^{M} w_k \Big[(1 - \alpha)\, x_{\text{clip}(i_0)} + \alpha\, x_{\text{clip}(i_1)}\Big]$$

This constructs a square, row-stochastic linear operator $\mathbf{M} \in \mathbb{R}^{N \times N}$ ($\mathbf{M}_{ij} \ge 0$, $\sum_j \mathbf{M}_{ij} = 1$).

---

## 3. Kernel Estimation from a Reference Spectrum

Given an uncharged reference spectrum $R(E)$ (e.g., `2AuPd TiO2 Fresh`) and a charged target spectrum $Y_{\text{chg}}(E)$ (e.g., `2NiPd TiO2 Fresh`) on the same core-level region:

### 3.1 Two-Component Shift Model
We model $Y_{\text{chg}}(E)$ as a non-negative linear combination of two shifted copies of the baseline-subtracted reference $R_{\text{sub}}(E) = \max(R(E) - b_R, 0)$ plus a constant background $b$:

$$\min_{\Delta_0, \Delta_1} \; \min_{w_0, w_1, b \ge 0} \left\| w_0 R_{\text{sub}}(E - \Delta_0) + w_1 R_{\text{sub}}(E - \Delta_1) + b - Y_{\text{chg}}(E) \right\|_2^2$$

1. **Coarse Grid Search**: Evaluates $(\Delta_0, \Delta_1)$ over $\Delta_0 \in [-0.5, 0.5]\text{ eV}$ and $\Delta_1 \in [\Delta_{\min}, \Delta_{\max}]$ (with $|\Delta_1 - \Delta_0| \ge 0.25\text{ eV}$), solving the inner Non-Negative Least Squares (NNLS) problem at each pair.
2. **Nelder-Mead Refinement**: Refines $(\Delta_0, \Delta_1)$ to sub-step precision.
3. **Normalization**: The dominant component ($w_0 \ge w_1$) is assigned as the primary peak ($\Delta_0$), giving the net differential charging shift $\Delta = \Delta_1 - \Delta_0$ and charged fraction $f = w_1 / (w_0 + w_1)$.

### 3.2 Continuous Charging Distribution (Regularized NNLS)
To capture asymmetric charging tails or multi-modal potential distributions without assuming two discrete peaks, we define a fine shift grid $\{\Delta_k\}$ (step $0.1\text{ eV}$) and solve:

$$\min_{\mathbf{w} \ge 0, \, b \ge 0} \left\| \sum_{k} w_k R_{\text{sub}}(E - \Delta_k) + b - Y_{\text{chg}}(E) \right\|_2^2 + \lambda_{\text{reg}}\, s^2 \|\mathbf{w}\|_2^2$$

where $s = \max(R_{\text{sub}})$ scales the ridge penalty. Weights below $0.5\%$ are pruned and the remaining kernel is renormalized to $\sum_k w_k = 1$.

### 3.3 Locked-Shift Per-Region Fraction Fitting
When applying the kernel across different elements (e.g., from Ti 2p to C 1s), the shift $\Delta = \Delta_1 - \Delta_0$ is locked, and if a matching reference region exists, $(w_0, w_1, b)$ are re-fitted via NNLS for that region alone.

---

## 4. Reciprocal-Space Theory & Diagnostics (Aspnes–Linford / Fourier-AI)

Recovering the uncharged spectrum from $Y_{\text{chg}} = K * Y_{\text{true}} + \eta$ (where $\eta$ is Poisson shot noise) is an inverse problem whose stability is governed by the behavior of signal and noise in **reciprocal (Fourier) space**. Following the formalism established by Hoffman *et al.* (2002) and developed for XPS by Aspnes, Linford, and co-workers (*J. Vac. Sci. Technol. A* **43**, 033401 (2025); *J. Appl. Phys.* **139**, 114903 (2026)):

1. **Exponential Signal Decay vs. Flat White-Noise Floor**: Smooth spectroscopic lineshapes (Voigt / Lorentzian–Gaussian) possess Fourier coefficients $|F_n|$ that decay **at least exponentially** with frequency index $n$, whereas uncorrelated counting noise has uniform expected power across all $n$.
2. **Endpoint-Discontinuity Elimination**: Because XPS regions exhibit an inelastic Shirley/Tougaard step ($y_{N-1} \neq y_0$) and non-zero edge slopes, taking a raw Discrete Fourier Transform (DFT) introduces periodic wrap-around jumps whose Fourier amplitudes decay algebraically as $O(n^{-1})$ (value jump) and $O(n^{-2})$ (slope jump), masking the exponential signal decay.

### 4.1 Reversible Linear Ramp Subtraction & Odd Periodic Extension
To analyze $\ln |F_n|$ without endpoint contamination:
1. Subtract the exact linear ramp connecting the window endpoints:
   $$L_i = y_0 + \frac{i}{N - 1}(y_{N-1} - y_0), \qquad \tilde{y}_i = y_i - L_i$$
   so that $\tilde{y}_0 = \tilde{y}_{N-1} = 0$ identically.
2. Construct the **odd (anti-symmetric) periodic reflection** of length $N_{\text{odd}} = 2(N - 1)$:
   $$\tilde{\mathbf{y}}_{\text{odd}} = \big[\tilde{y}_0, \tilde{y}_1, \dots, \tilde{y}_{N-1}, -\tilde{y}_{N-2}, \dots, -\tilde{y}_1\big]$$
   Because $\tilde{\mathbf{y}}_{\text{odd}}$ is odd about both $0$ and $N-1$ with zeros at the hinges, both its $0$-th derivative (value) and $1$-st derivative (slope) are continuous across periodic boundaries, completely eliminating $n^{-1}$ and $n^{-2}$ leakage. Mode $k$ of $\mathcal{F}\{\tilde{\mathbf{y}}_{\text{odd}}\}$ corresponds to $n = k / 2$ cycles across the $N$-point scan window.

### 4.2 Automated Two-Line Cutoff Detection ($n_c$)
On $\ln |F(n)|$ ($n > 0$), the spectrum separates into a linear signal-decay regime and a horizontal white-noise plateau. We solve the piecewise regression over candidate split indices $k$:

$$\min_{k,\, a_1,\, b_1 < 0,\, c_2} \left[ \sum_{i < k} \big(\ln |F(n_i)| - (a_1 + b_1 n_i)\big)^2 + \sum_{i \ge k} \big(\ln |F(n_i)| - c_2\big)^2 \right]$$

The intersection of the two fitted lines automatically places the reciprocal-space signal-to-noise cutoff without manual tuning:

$$n_c = \frac{c_2 - a_1}{b_1}$$

(On `Dom_Conway_TiO2_Sampels.vms`, this automatically adapts per region: $n_c \approx 45.6$ for high-count `Ti2p Scan`, $34.5$ for `O1s Scan`, and $31.1$ for lower-count `C1s Scan`.)

### 4.3 The Gauss–Hermite Transfer Function $H_{\text{GH}}(n)$
Conventional direct-space filters (boxcar, low-order Savitzky–Golay) exhibit oscillating transfer functions in reciprocal space (leaking high-frequency noise) and roll off prematurely at low $n$ (distorting peak heights and FWHMs). By contrast, the order-$M$ **Gauss–Hermite (GH) transfer function** (Hoffman *et al.*, 2002):

$$H_{\text{GH}}(n; n_{\text{GH}}, M) = \exp\!\left[-\left(\frac{n}{n_{\text{GH}}}\right)^2\right] \sum_{m=0}^{M} \frac{1}{m!}\left(\frac{n}{n_{\text{GH}}}\right)^{2m}$$

is the truncated Taylor expansion of $e^{+u^2}$ multiplied by $e^{-u^2}$ ($u = n / n_{\text{GH}}$). Consequently:
- **Maximally Flat Passband (Butterworth Criterion)**: $H_{\text{GH}}(0) = 1$ and its first $2M + 1$ derivatives vanish at $n = 0$ ($H_{\text{GH}}(u) = 1 - \frac{u^{2M+2}}{(M+1)!} + O(u^{2M+4})$), preserving all low-order lineshape coefficients with virtually zero distortion.
- **Monotonic Gaussian Roll-Off**: Above the cutoff, $H_{\text{GH}}(n) \to 0$ smoothly and monotonically without sidelobes or Gibbs ringing.
- **Half-Power Cutoff Scaling**: Defining $u_{1/2}(M)$ via $H_{\text{GH}}(u_{1/2}; 1, M) = 0.5$ (for $M = 4$, $u_{1/2} \approx 2.1612$), an effective reciprocal-space cutoff $n_c$ maps directly to $n_{\text{GH}} = n_c / u_{1/2}(M)$ (matching Aspnes & Linford's equivalence $n_c = 7 \leftrightarrow n_{\text{GH}} = 3.24$).

### 4.4 Full-Sweep Binary & Magnitude-Weighted Residual Maps
To give transparent visual verification of the cutoff $n_c$, we sweep candidate cutoffs $n_c \in [2.5, n_{c,\max}]$, filter the spectrum at each cutoff, and plot the residual matrix $R(n_c, E_i) = y_i - \hat{y}_i(n_c)$ as a 2D heatmap in two complementary views:
1. **Binary Sign View**: $\text{sign}\big(R(n_c, E_i)\big) \in \{-1, +1\}$.
2. **Magnitude-Weighted View**: $\tanh\!\big(R(n_c, E_i) / (1.5\,\sigma_{\text{noise}})\big) \in (-1, +1)$.

Below the true cutoff ($n_c$ too small), contiguous single-color bands appear at peak positions, warning of structured lineshape distortion. At and above the optimal $n_c$, colors mix randomly like white shot noise.

---

## 5. The Four Deconvolution & Correction Methods

```mermaid
flowchart LR
    Y["Measured Spectrum y"] --> F["1. Gauss-Hermite Fourier<br/>(Reciprocal space, auto n_c)"]
    Y --> M["Direct-Space Operator M(Δ, w)"]
    M --> T["2. Tikhonov NNLS<br/>(Curvature penalty λ)"]
    M --> RL["3. Richardson-Lucy<br/>(Poisson MLE, N_iter)"]
    M --> SS["4. Shift & Subtract<br/>(Algebraic stripping)"]
    F --> Out["Corrected Spectrum x"]
    T --> Out
    RL --> Out
    SS --> Out
```

### Method 1: Gauss–Hermite Reciprocal-Space Fourier Deconvolution (`gauss_hermite_fourier`)
By the Convolution Theorem, differential charging in direct space corresponds to multiplication by the kernel transfer function $\hat{K}(f)$ in reciprocal space:

$$\hat{K}(f) = \sum_{k=1}^{M_K} w_k \exp\!\left(-2\pi i f \frac{\Delta_k}{\delta E}\right)$$

Note that for a two-component shift with $w_0 > w_1$, $|\hat{K}(f)| \ge w_0 - w_1 > 0$ for all frequencies $f$, so $\hat{K}(f)$ never vanishes. To handle asymmetric shifts without wrap-around across the XPS inelastic step, we embed $\mathbf{y}$ into a $C^1$-smooth periodic domain of length $N_{\text{ext}}$ consisting of flat left asymptotic padding ($y_{\text{left}}$), the data $\mathbf{y}$, flat right inelastic-plateau padding ($y_{\text{right}}$), and a raised-cosine bridge returning smoothly from $y_{\text{right}}$ to $y_{\text{left}}$:

$$b_{\text{cos}}(t) = \frac{y_{\text{right}} + y_{\text{left}}}{2} + \frac{y_{\text{right}} - y_{\text{left}}}{2}\cos(t), \qquad t \in [0, \pi]$$

Transforming $\mathbf{y}_{\text{ext}}$ via FFT, scaling $n_{\text{GH,ext}} = (n_c / u_{1/2}) \cdot (N_{\text{ext}} / N)$, and applying the Gauss–Hermite regularized inverse filter yields:

$$\hat{X}_{\text{ext}}(m) = H_{\text{GH}}(|m|; n_{\text{GH,ext}}, M) \, \frac{\hat{K}^*(f_m)}{|\hat{K}(f_m)|^2 + \epsilon} \, F_{\text{ext}}(m)$$

Inverse FFT followed by slicing the central $N$ points and non-negativity projection $\mathbf{x}^* = \max(\mathbf{x}, \mathbf{0})$ recovers the decharged spectrum in $O(N \log N)$ time.
- **Strengths**: Completely automated per-region cutoff $n_c$; zero passband attenuation ($H_{\text{GH}} \approx 1$ across signal modes, avoiding peak broadening); simultaneously removes differential charging and high-frequency shot noise.

---

### Method 2: Tikhonov-Regularized Non-Negative Least Squares (`tikhonov_nnls`)
With baseline $b = \min(y_0, y_{N-1})$ and $\mathbf{y}_{\text{sub}} = \max(\mathbf{y} - b, \mathbf{0})$, Tikhonov regularization solves:

$$\mathbf{x}^* = \arg\min_{\mathbf{x} \ge 0} \left( \|\mathbf{M}\mathbf{x} - \mathbf{y}_{\text{sub}}\|_2^2 + \lambda \|\mathbf{D}_2 \mathbf{x}\|_2^2 \right)$$

where $(\mathbf{D}_2 \mathbf{x})_i = x_i - 2x_{i+1} + x_{i+2}$ is the discrete second-derivative operator, solved exactly via Lawson–Hanson NNLS on the augmented system:

$$\min_{\mathbf{x} \ge 0} \left\| \begin{bmatrix} \mathbf{M} \\ \sqrt{\lambda}\,\mathbf{D}_2 \end{bmatrix} \mathbf{x} - \begin{bmatrix} \mathbf{y}_{\text{sub}} \\ \mathbf{0} \end{bmatrix} \right\|_2^2$$

- **Strengths**: Direct-space non-negativity constraint enforced inside the solver; works for arbitrary discrete and continuous kernels.
- **Comparison to GH-Fourier**: In reciprocal space, the $\mathbf{D}_2$ penalty acts as an algebraic filter $[1 + 16\lambda\sin^4(\pi n/N)]^{-1}$, which rolls off more gradually than Gauss–Hermite and requires choosing $\lambda$.

---

### Method 3: Richardson–Lucy Iterative Deconvolution (`richardson_lucy`)
Maximizes the Poisson log-likelihood of $\mathbf{y}_{\text{sub}} \sim \text{Poisson}(\mathbf{M}\mathbf{x})$ via multiplicative Expectation–Maximization updates:

$$x_j^{(t+1)} = x_j^{(t)} \cdot \frac{\sum_{i=0}^{N-1} M_{ij}\, \dfrac{y_{\text{sub}, i}}{(\mathbf{M}\mathbf{x}^{(t)})_i}}{\sum_{i=0}^{N-1} M_{ij}}$$

- **Strengths**: Strictly non-negative ($x_j^{(t)} > 0$) and strictly count/area-conserving at every iteration; iteration count $T$ acts as a semi-convergent stopping rule.

---

### Method 4: Two-Component Iterative Shift-and-Subtract (`shift_subtract`)
For a discrete dominant component $(w_{\text{dom}}, \Delta_{\text{dom}})$ with $w_{\text{dom}} > 0.5$, iterates the fixed-point contraction (12 steps):

$$x^{(t+1)}(E) = \max\!\left(0,\; \frac{y_{\text{sub}}(E + \Delta_{\text{dom}}) - \sum_{k \neq \text{dom}} w_k\, x^{(t)}\big(E - (\Delta_k - \Delta_{\text{dom}})\big)}{w_{\text{dom}}}\right)$$

- **Strengths**: Pure algebraic stripping with zero smoothing penalty when $w_{\text{chg}} \ll w_{\text{dom}}$; leaves raw Poisson noise statistics unsmoothed if raw noise retention is desired.

---

## 6. Summary Comparison of the Four Methods

| Property | Gauss–Hermite Fourier | Tikhonov NNLS | Richardson–Lucy | Shift & Subtract |
| :--- | :--- | :--- | :--- | :--- |
| **Mathematical Basis** | Reciprocal-space inverse + maximally flat GH window | $L_2$ penalized NNLS with $\mathbf{D}_2$ curvature penalty | Poisson Maximum-Likelihood EM | Fixed-point algebraic stripping |
| **Regularization Control** | **Automated** two-line $n_c$ (or manual $n_c, M$) | Manual smoothness $\lambda$ | Manual iteration count $T$ | Fixed 12-step contraction |
| **Passband Signal Distortion** | Minimal ($2M+1$ zero derivatives at $n=0$) | Mild curvature damping at peak apices | Low at moderate $T$ | Zero smoothing |
| **Noise Removal** | Exponential suppression above $n_c$ | Algebraic ($O(n^{-4})$) suppression | Amplifies noise if $T$ too high | Retains/slightly scales raw noise |
| **Kernel Support** | Discrete & Continuous | Discrete & Continuous | Discrete & Continuous | Discrete (small $w_{\text{chg}}$) |

---

## 7. Validation Metrics, Transmission Preservation & References

1. **Forward Reconstruction $R^2$**: $R^2 = 1 - \sum_i (y_i - \hat{y}_i)^2 / \sum_i (y_i - \bar{y})^2$ verifies self-consistency under forward charging convolution.
2. **Area Ratio**: $\int y_{\text{corr}}(E)\,dE / \int y_{\text{orig}}(E)\,dE \approx 1.00$ verifies preservation of quantitative XPS peak areas.
3. **Transmission Preservation**: All ISO 14976 VAMAS `DS_ANPROPID_TXFN_*` header coefficients and per-point `Transmission` columns are preserved verbatim in `.vms` and `.csv` exports.

### Key Literature References
- D. K. Hoffman, D. J. Kouri, and E. Pollak, "Reducing Gaussian filtering error in function and derivative values," *Comput. Phys. Commun.* **147**, 759–769 (2002).
- L. V. Le, Y. D. Kim, and D. E. Aspnes, "Quantitative assessment of linear noise-reduction filters for spectroscopy," *Opt. Express* **28**, 38917–38933 (2020).
- A. J. Lizarbe, K. S. Wright, G. Lewis, G. Murray, D. E. Austin, J. Terry, D. E. Aspnes, and M. R. Linford, "The case for denoising/smoothing X-ray photoelectron spectroscopy data by Fourier analysis," *J. Vac. Sci. Technol. A* **43**, 033401 (2025).
- D. E. Aspnes, L. V. Le, and Y. D. Kim, "Engineering the optimal filter: Quantitative assessment of linear noise-reducing filters in spectroscopy," *J. Appl. Phys.* **139**, 114903 (2026).
- M. R. Linford *et al.*, Fourier-AI Tutorials & Cutoff Placement Literature, `https://fourier-ai.com/literature` (2026).
