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

This constructs a square, row-stochastic linear operator $\mathbf{M} \in \mathbb{R}^{N \times N}$ ($\mathbf{M}_{ij} \ge 0$, $\sum_j \mathbf{M}_{ij} = 1$). Before inversion, an edge baseline $b = \min(y_0, y_{N-1})$ is subtracted so the active signal $\mathbf{y}_{\text{sub}} = \max(\mathbf{y} - b, \mathbf{0})$ decays cleanly toward zero at the window edges, avoiding boundary artifacts.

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

## 4. The Three Deconvolution & Correction Methods

Once $\mathbf{M}$ is known, recovering $\mathbf{x} \approx \mathbf{y}_{\text{true}} - b$ from $\mathbf{M}\mathbf{x} \approx \mathbf{y}_{\text{sub}}$ is an **inverse problem**. Because $\mathbf{M}$ acts as a smoothing/splitting operator, naive inversion ($\mathbf{M}^{-1}\mathbf{y}_{\text{sub}}$) amplifies experimental Poisson noise. Each of the three methods regularizes this inversion differently:

```mermaid
flowchart LR
    Y["Measured Spectrum y_sub"] --> M["Forward Operator M(Δ, w)"]
    M --> T["1. Tikhonov NNLS<br/>(Curvature penalty λ)"]
    M --> RL["2. Richardson-Lucy<br/>(Poisson MLE, N_iter)"]
    M --> SS["3. Shift & Subtract<br/>(Algebraic stripping)"]
    T --> Out["Corrected Spectrum x + b"]
    RL --> Out
    SS --> Out
```

### Method 1: Tikhonov-Regularized Non-Negative Least Squares (`tikhonov_nnls`)
Tikhonov regularization solves a penalized convex optimization problem:

$$\mathbf{x}^* = \arg\min_{\mathbf{x} \ge 0} \left( \|\mathbf{M}\mathbf{x} - \mathbf{y}_{\text{sub}}\|_2^2 + \lambda \|\mathbf{D}_2 \mathbf{x}\|_2^2 \right)$$

where $\mathbf{D}_2 \in \mathbb{R}^{(N-2) \times N}$ is the discrete second-derivative (curvature) operator:

$$(\mathbf{D}_2 \mathbf{x})_i = x_i - 2x_{i+1} + x_{i+2}, \qquad i = 0, \dots, N-3$$

In augmented matrix form, this is solved exactly via Lawson-Hanson NNLS:

$$\min_{\mathbf{x} \ge 0} \left\| \begin{bmatrix} \mathbf{M} \\ \sqrt{\lambda}\,\mathbf{D}_2 \end{bmatrix} \mathbf{x} - \begin{bmatrix} \mathbf{y}_{\text{sub}} \\ \mathbf{0} \end{bmatrix} \right\|_2^2$$

- **Strengths**: Works for **both** discrete two-component and continuous kernels; guarantees $\mathbf{x} \ge 0$ (no negative ringing); $\lambda$ smoothly trades peak sharpness against noise suppression.
- **Role of $\lambda$**: Small $\lambda$ ($\sim 0.01$) preserves narrowest features; larger $\lambda$ ($\sim 0.1 - 0.5$) suppresses noise amplification in noisy regions (e.g., low-count trace elements).

---

### Method 2: Richardson-Lucy Iterative Deconvolution (`richardson_lucy`)
Originally derived for Poisson-distributed photon counting (astronomy and spectroscopy), Richardson-Lucy (RL) maximizes the Poisson log-likelihood of $\mathbf{y}_{\text{sub}} \sim \text{Poisson}(\mathbf{M}\mathbf{x})$ via an Expectation-Maximization update:

$$x_j^{(t+1)} = x_j^{(t)} \cdot \frac{\sum_{i=0}^{N-1} M_{ij}\, \dfrac{y_{\text{sub}, i}}{(\mathbf{M}\mathbf{x}^{(t)})_i}}{\sum_{i=0}^{N-1} M_{ij}}$$

Initialized with $\mathbf{x}^{(0)} = \max(\mathbf{y}_{\text{sub}}, 10^{-6})$ and iterated $T$ times (default $T = 25$).

- **Properties**:
  1. **Strict Non-Negativity**: Since $M_{ij} \ge 0$, $y_{\text{sub}, i} \ge 0$, and $x_j^{(0)} > 0$, every iterate remains strictly non-negative.
  2. **Exact Count Conservation**: Summing over $j$ shows $\sum_j x_j^{(t+1)} = \sum_i y_{\text{sub}, i}$ (up to boundary clamping), preserving total integrated peak area.
  3. **Semi-Convergence**: Iteration count $T$ acts as the regularization parameter—early iterations recover the main differential shift cleanly, while excessive iterations ($T > 100$) begin fitting high-frequency shot noise.

---

### Method 3: Two-Component Iterative Shift-and-Subtract (`shift_subtract`)
When charging is dominated by a discrete main peak $(w_{\text{dom}}, \Delta_{\text{dom}})$ and one or more smaller satellite shifts $(w_k, \Delta_k)$ with $w_{\text{dom}} > 0.5$, the forward equation can be rearranged as a fixed-point contraction:

$$x(E) = \frac{y_{\text{sub}}(E + \Delta_{\text{dom}}) - \sum_{k \neq \text{dom}} w_k\, x\big(E - (\Delta_k - \Delta_{\text{dom}})\big)}{w_{\text{dom}}}$$

Starting from $x^{(0)}(E) = y_{\text{sub}}(E + \Delta_{\text{dom}})$, we iterate 12 times with non-negativity clamping:

$$x^{(t+1)}(E) = \max\!\left(0,\; \frac{y_{\text{sub}}(E + \Delta_{\text{dom}}) - \sum_{k \neq \text{dom}} w_k\, x^{(t)}\big(E - (\Delta_k - \Delta_{\text{dom}})\big)}{w_{\text{dom}}}\right)$$

- **Strengths**: Zero artificial broadening (no smoothing penalty); exact algebraic inversion of a discrete two-component shift when $w_{\text{chg}} \ll w_{\text{dom}}$ (e.g., $8\%$ charged fraction).
- **Limitations**: Less suited for broad continuous kernels or large charged fractions ($w_{\text{chg}} \to 50\%$), where the contraction factor $w_{\text{chg}} / w_{\text{dom}} \to 1$ slows convergence and amplifies noise.

---

## 5. Summary Comparison of Methods

| Property | Tikhonov NNLS | Richardson-Lucy | Shift & Subtract |
| :--- | :--- | :--- | :--- |
| **Statistical / Mathematical Basis** | $L_2$ penalized NNLS with 2nd-derivative smoothness | Poisson Maximum-Likelihood EM | Fixed-point algebraic stripping |
| **Kernel Support** | Discrete & Continuous | Discrete & Continuous | Best for Discrete (2-component) |
| **Regularization Control** | Smoothness $\lambda$ | Iteration count $T$ | None (implicit via 12 iterations) |
| **Non-Negativity** | Guaranteed ($\mathbf{x} \ge 0$) | Guaranteed ($\mathbf{x} > 0$) | Clamped ($\max(0, \cdot)$) |
| **Area Conservation** | High ($\approx 0.995 - 1.00$) | Exact | High (when $w_{\text{chg}} \ll w_{\text{dom}}$) |

---

## 6. Validation Metrics & Transmission Preservation

1. **Forward Reconstruction $R^2$**: After computing $\mathbf{x}^*$, we forward-convolve it ($\hat{\mathbf{y}} = \mathbf{M}\mathbf{x}^* + b$) and compute:
   $$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$
   Values $R^2 > 0.999$ confirm that the corrected spectrum faithfully reproduces the measured spectrum when subjected to the charging kernel.
2. **Area Ratio**: $\int y_{\text{corr}}(E)\,dE / \int y_{\text{orig}}(E)\,dE \approx 1.00$ verifies that quantitative XPS stoichiometry is preserved.
3. **Transmission Preservation**: In ISO 14976 VAMAS export, all `DS_ANPROPID_TXFN_*` header coefficients and per-point `Transmission` corresponding variable columns are preserved verbatim, ensuring that subsequent sensitivity-factor (RSF) and transmission-corrected atomic % quantification in CasaXPS remains valid.
