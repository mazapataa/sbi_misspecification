# 3. Theory and notation

This section fixes the notation and the formulas behind every number in the report. The source of truth is CLAUDE.md §2 and the code in `src/msbi/`. Each equation carries:
- **Code:** the `file:function` that implements it;
- **Status:** one of
  - *standard*, with a reference verified in `report/references_verified.csv`;
  - *standard, no verified reference*, for textbook results whose classical reference was not verified in P1;
  - *derived here*, with the derivation in Appendix 3.A.

Labels follow CLAUDE.md §5 (**SOURCED**, **INFERRED**, **SPECULATIVE**).

**Citations and their limits.** The keys used here are `amara2008`, `kennedy2001`, `brynjarsdottir2014`, `frazier2020`, `coles1991`, `cranmer2020`, `tejerocantero2020`, `yao2018` and `yantovskibarth2026`, all verified in `report/references_verified.csv`: the DOIs against Crossref (P1), and arXiv:2611.33282 by the technical lead via the arXiv API on 1 Jan 2027 (P3b; export.arxiv.org is unreachable from this machine).
- Read status (from `report/references_verified.csv`):
  - abstract only: `amara2008`, `frazier2020`, `coles1991`, `cranmer2020`;
  - read in full: `brynjarsdottir2014` (user's PDF, author manuscript of 9 June 2014) and `yantovskibarth2026` (READING_LIST);
  - read §1.1: `yao2018`;
  - verified bibliographically but not read: `kennedy2001`, `tejerocantero2020`.
- Statements attributed to a paper that was not read, or read only in the abstract, give the standard form only.
- The pointer to §4.2 of `brynjarsdottir2014` comes from the M8 task brief. The paper is recorded as read in full by the user, but the pointer was not checked against the text in writing this section.
- Estimator (a) is attributed to `yantovskibarth2026` (arXiv:2611.33282), §2, where CLAUDE.md §2 and §3e place it: the estimator is exact for a Gaussian likelihood. The condition that $C$ must not depend on $\theta$ is our own derivation and could not be checked against the paper (CLAUDE.md §3e). The derivation is kept in Appendix 3.A.5.

---

## 3.1 Testbed

### 3.1.1 Gaussian random field

$$
P(k;\theta) = A\,(k/k_0)^{-n}, \qquad \ln P(k;\theta) = g(k)^\top\theta, \qquad g(k) = (1,\,-\ln k)^\top, \qquad \theta = (\ln A,\, n),\ \ \theta_0 = (0,\,2). \tag{T1}
$$

**Symbols.**
- $k = |\mathbf k|$ is the wavenumber and $k_0$ the pivot. **The code hard-wires $k_0 = 1$**: it builds $P = \exp(\ln A - n\ln k)$.
- $g$ is the log-tangent (design) vector and $\theta_0$ the fiducial.

**Code.** `spectra.py:design` ($g$); `m7.py:summaries_at` and `fields.py:field_from_ft` (the spectrum that generates the maps); `spectra.py:TH0`.

**Status.** Model definition, SOURCED from CLAUDE.md §2.

**Geometry** (CLAUDE.md §3a, SOURCED; `configs/wp1_lognormal.yaml`, `configs/wp2_npe.yaml`):
- pixel size $\Delta_{\rm pix} = 0.4$ and $N \in \{64, 128, 256, 512\}$, so $L = N\Delta_{\rm pix}$;
- $k_f = 2\pi/L$ and $k_{\rm Nyq} = \pi/\Delta_{\rm pix} \approx 7.85$;
- analysis range $k \in [2k_f,\, k_{\max} = 5]$;
- $N \in \{64, 128\}$ for the NPE stages.

**Prior boxes** (SOURCED: `configs/wp2_npe.yaml`, `configs/m7_npe3x.yaml`):
- training: $\ln A \in [-1, 1]$, $n \in [1, 3]$;
- widened (remedy "widen"): $\ln A \in [-3, 3]$, $n \in [-1, 5]$.

A field realisation is $\delta_{\mathbf k} = \sqrt{P(k)\,N^2/L^2}\;Z_{\mathbf k}$ with $Z$ the FFT of white noise and $\delta_{\mathbf 0} = 0$ (`fields.py:gaussian_field`, `fields.py:field_from_ft`). Reusing the same $Z$ at different $\theta$ or under different discrepancies gives **common random numbers**, and hence paired simulations (`fields.py:white_noise_ft`; `m7.py:summaries_at` seeds by [seed, N, tag, batch] and not by profile).

**Binned spectrum and its exact law.** Bin $b$ holds $n_b$ independent half-plane lattice modes. The grid uses lattice counts, the continuum count $N_b$ is kept only for the pilot geometry, and bins are merged until each holds at least 8 modes:

$$
\hat P_b = \frac{1}{n_b}\sum_{\mathbf k \in b} |\delta_{\mathbf k}|^2, \qquad \hat P_b \sim \mu_b(\theta)\;\mathrm{Gamma}(n_b,\,1/n_b), \qquad \mu_b(\theta) = \frac{1}{n_b}\sum_{\mathbf k\in b} P(k;\theta), \qquad N_b = \frac{(k_{\rm hi}^2 - k_{\rm lo}^2)L^2}{8\pi}. \tag{T2}
$$

**Code.** `spectra.py:lattice`, `Lattice.bins` ($n_b$, merging), `GridBins.mean` ($\mu_b$), `GridBins.sample` and `spectra.py:sample_binned` (gamma draws), `spectra.py:make_bins` ($N_b$, pilot), `fields.py:binned_power_r` ($\hat P_b$ from maps).

**Status.** Standard, no verified reference. The step from the exponential law of $|\delta_{\mathbf k}|^2$ to the gamma law is derived here (3.A.1).

### 3.1.2 Lognormal field and per-map normalisation

$$
x = \frac{e^{g}}{\overline{e^{g}}}, \qquad \overline{e^{g}} = \frac{1}{N^2}\sum_{\text{pixels}} e^{g}, \tag{T3}
$$

**Symbols.** $g$ is a zero-mean Gaussian map with spectrum (T1), possibly modified by a discrepancy profile, and the bar is the mean over the map's own pixels, so that $\bar x = 1$ exactly for every map.

**Code.** `fields.py:lognormal_from_gaussian` (with `normalize=True`, the default).

**Status.**
- The lognormal model of the density field is standard (`coles1991`, abstract read).
- **Per-map normalisation is a project decision** (CLAUDE.md §3f, F2). It replaced $x = e^{g - \sigma^2(\theta)/2}$, which made $\overline{\ln x} = -\sigma^2(\theta)/2$ hold exactly for every map, because the $k = 0$ mode of $g$ is zero. That is a noise-free function of $\theta$, absent from real data. SOURCED: CLAUDE.md §3f, F1, with an s.d. across maps of $3.1\times10^{-8}$.
- `normalize=False` reproduces the old simulator for controls only.

### 3.1.3 Summaries

All NPEs and templates work in log-summary space. **Code:** `m7.py:summaries_at` returns $\ln s$; `summaries.py:summarize` computes the summaries.

$$
s_{\rm PS} = \big(\ln \hat P_b\big)_b, \qquad
s_{\ell_1} = \Big(\ln \tfrac{1}{N^2}\textstyle\sum_{\rm pix}\big|G_{\sigma_j}\!*x - G_{\sigma_{j+1}}\!*x\big|\Big)_{j=1}^{4}, \qquad
z = \mathrm{CNN}\big(\operatorname{asinh}(x-1)\big)\in\mathbb R^{16}. \tag{T4}
$$

**Symbols.**
- $G_\sigma*$ denotes Gaussian smoothing with $\sigma \in \{1,2,4,8,16\}$ pixels. The $\ell_1$ bands are differences of consecutive smoothings.
- **Peak counts** were used in WP1 only: 8-neighbour local maxima of the $\sigma = 1$ px map, counted in 9 height bins. The bins were set in units of the fiducial s.d. in M2, and from M2c on at A1 quantiles.
- The CNN has a 16-dim output and 66k parameters, and is trained end to end with a MAF on $z$.

**Code.** `summaries.py:smooth_bank`, `wavelet_l1`, `peak_counts`, `peak_quantile_edges`, `power_spectrum`; `nets.py:make_cnn`, `nets.py:prep` (the asinh input transform), `nets.py:train_cnn`.

**Status.** Project design choices, fixed a priori (SOURCED: the `summaries.py` module docstring and CLAUDE.md §3b).

---

## 3.2 Misspecification as a summary-space discrepancy

### 3.2.1 Mean model, tangent, covariance, discrepancy

$$
\mu(\theta) = \mathbb E_{P^{(0)}_\theta}[s], \qquad J = \partial\mu/\partial\theta^\top\big|_{\theta_0}\in\mathbb R^{d\times p}, \qquad C = \operatorname{Cov}_{P^{(0)}_{\theta_0}}[s], \qquad \Delta = \mathbb E_{P^*}[s] - \mu(\theta_0). \tag{T5}
$$

**Symbols.** $P^{(0)}$ is the training simulator, $P^*$ the process that generated the observation (emulated by an alternative simulator), $d = \dim s$ and $p = 2$.

**Code.**
- Simulated version: `geometry.py:estimate_geometry` and `_prepare`. $J$ comes from central differences with common random numbers, $C$ from 2,000 fiducial maps.
- Analytic PS version: $J = g$ and $C^{-1} = \mathrm{diag}(n_b)$ to leading order, in `geometry.py:projector` and `spectra.py:binned_info`.
- The inverse covariance is Hartlap-corrected, $\widehat{C^{-1}} = \frac{n-d-2}{n-1}\hat C^{-1}$, in `geometry.py:hartlap_inverse` (status: standard correction, no verified reference).

**Status.** Definitions, SOURCED from CLAUDE.md §2. The link to model discrepancy is below.

**Relation to model discrepancy** (SOURCED, standard form, papers not read). In the calibration framework of `kennedy2001`, an observation is modelled as simulator output plus a discrepancy term plus noise. Here that discrepancy is carried in summary space as $\Delta$. The non-identifiability between the discrepancy and the physical parameters that `brynjarsdottir2014` discusses (task brief: §4.2, unchecked) is, in first-order form, exactly the component $\Pi\Delta$ below: the part of the discrepancy that a parameter shift can mimic. INFERRED (our mapping).

### 3.2.2 Fisher matrix, projector, absorbed and detectable parts

$$
F = J^\top C^{-1} J, \qquad \Pi = F^{-1}J^\top C^{-1}, \qquad \theta^\dagger - \theta_0 \approx \Pi\Delta, \qquad b_k = \frac{(\Pi\Delta)_k}{\sigma_k},\ \ \sigma_k = \sqrt{(F^{-1})_{kk}}, \qquad \Delta_\perp = (I - J\Pi)\Delta. \tag{T6}
$$

**Symbols.**
- $\Pi$ is the $C^{-1}$-orthogonal projector onto the tangent space, expressed in parameter coordinates.
- $\Pi\Delta$ is the **absorbed** shift and $b$ the standardised first-order bias.
- $\Delta_\perp$ is the **detectable** residual. It satisfies $J^\top C^{-1}\Delta_\perp = 0$.

**Code.**
- `geometry.py:linear_geometry` (general $J$, $C$), `geometry.py:projector` and `geometry.py:analyze` (analytic PS);
- `spectra.py:fisher` (continuum, $F = \sum_b N_b g_b g_b^\top$), `spectra.py:binned_info` (lattice);
- `spectra.py:linear_shift` ($b_{\rm lin} = F^{-1}\sum_b N_b g_b \ln(P^*_b/P_{\theta_0,b})$);
- `influence.py:fisher_prediction` (the same formula used as a WP2 baseline).

**Status.** Standard: the first-order systematic-bias ("Fisher bias") formula of `amara2008`, abstract read. The decomposition into $\Pi\Delta$ and $\Delta_\perp$ is its geometric reading (CLAUDE.md §1, §2).

**Pseudo-true value** (exact, analytic PS):

$$
\theta^\dagger = \arg\min_\theta \sum_b n_b\Big[\ln\mu_b(\theta) + \mu^*_b/\mu_b(\theta)\Big], \tag{T7}
$$

This is the minimiser of the expected Whittle/gamma negative log-likelihood under $P^*$.

**Code.** `spectra.py:pseudo_true_shift` (continuum), `spectra.py:pseudo_true_binned` and `spectra.py:fit_binned` (lattice).

**Status.** Standard: the concentration of a misspecified posterior on a pseudo-true value (`frazier2020`, abstract read). The explicit Whittle form is SOURCED from CLAUDE.md §2.

**Residual identity** (why the fit residual is not a bias estimate):

$$
b_{\rm res} \equiv F^{-1}\sum_b N_b g_b r_b = b_{\rm lin} - (\theta^\dagger - \theta_0), \qquad r = \ln P^* - \ln P_{\theta^\dagger}. \tag{T8}
$$

**Code.** `spectra.py:residual_shift`; tested in `tests/test_geometry.py`.

**Status.** Derived here (3.A.4; SOURCED as a fact in CLAUDE.md §3).

### 3.2.3 Noncentrality and detectability

$$
\lambda = n\,\Delta_\perp^\top C^{-1}\Delta_\perp, \qquad \gamma^2 = \frac{\lambda}{\max_k b_k^2}, \qquad \gamma^2_M = \frac{\lambda}{(\theta^\dagger-\theta_0)^\top F\,(\theta^\dagger-\theta_0)} \le \gamma^2. \tag{T9}
$$

**Symbols.**
- $n$ is the number of independent modes or patches. **In the code $C$ is the covariance of one map's summary, so $n$ is already inside $C^{-1}$** (`geometry.py:LinearGeometry`, the comment on `lam`).
- $\gamma^2$ is the primary definition (decision D, CLAUDE.md §2), and the 130/280 thresholds refer to it.
- Both ratios are NaN when $\max_k|b_k| < 10^{-12}$, because they are then 0/0.

**Code.**
- `geometry.py:linear_geometry` (linear $\lambda$, $\gamma^2$, $\gamma^2_M$) and `geometry.py:gamma2`, `geometry.py:gamma2_fisher` (with the NaN guard);
- analytic PS: `spectra.py:noncentrality`, the exact Whittle form $\lambda = \sum_b N_b(P^*_b/P_{\theta^\dagger,b} - 1)^2$, whose first order is `Decomposition.lam_lin`.

**Status.**
- $\lambda$ as a noncentrality is standard, no verified reference.
- $\gamma^2$ and $\gamma^2_M$ are project definitions (CLAUDE.md §2, decision D). The inequality $\gamma^2_M\le\gamma^2$ is derived here by Cauchy–Schwarz (3.A.2).
- The **area independence** of $\gamma^2$ for Gaussian summaries is derived here (3.A.2).

**The requirement $\gamma^2 \ge 130$.** A goodness-of-fit test has power $\beta$ against noncentrality $\lambda$ when $\lambda \ge \lambda_\beta$. To flag a bias as small as $b_{\rm tol}$, the test needs $\gamma^2 b_{\rm tol}^2 \ge \lambda_\beta$:

$$
\gamma^2 \ \ge\ \gamma^2_{\rm req} = \frac{\lambda_\beta(\nu,\alpha)}{b_{\rm tol}^2}, \qquad \Pr\!\big[\chi'^2_\nu(\lambda_\beta) > \chi^2_{\nu,1-\alpha}\big] = \beta. \tag{T10}
$$

**Values.**
- With $\nu = 18$, $\alpha = 0.05$ and $b_{\rm tol} = 0.3$: $\beta = 0.5$ gives $\lambda_{0.5} = 11.73$ and $\gamma^2_{\rm req} = 130.3$; $\beta = 0.9$ gives $\lambda_{0.9} = 25.16$ and $\gamma^2_{\rm req} = 279.5$. INFERRED: computed with the committed `evidence.py:lambda_beta_chi2`.
- The rounded values 130 and 280 are fixed in `configs/thresholds.yaml` (SOURCED).
- Status: derived here (3.A.3).

**Caveats** (SOURCED: CLAUDE.md §3b, §3c).
- The 18-dof figure is the pilot's GoF test. Summaries with a larger effective dimension need a larger $\lambda$ for the same power, so using 130 is conservative for the verdict "no summary reaches the requirement".
- The verdict tables also report a Monte Carlo $\lambda_\beta$ that does not assume a $\chi^2$ null: `evidence.py:lambda_beta_mc`, reported in `results/summary/wp1_dp1_mc.csv`.

---

## 3.3 Influence maps and templates (WP2)

### 3.3.1 Influence map and template propagation

$$
I = \frac{\partial\,\mathbb E_q[\theta\mid s]}{\partial s^\top}\in\mathbb R^{p\times d}, \qquad \hat b = \frac{I\,\hat\Delta_K}{\sigma}, \qquad \hat\Delta_K = \frac1K\sum_{i=1}^{K}\big[s^{\rm alt}_i - s^{(0)}_i\big]_{\theta_{\rm ref}}. \tag{T11}
$$

**Symbols.**
- $q$ is the amortised posterior, and the division by $\sigma$ is componentwise ($\sigma$ = posterior s.d.).
- $\hat\Delta_K$ is the template: the mean difference between $K$ runs of the alternative simulator and of the training simulator at $\theta_{\rm ref}$.
- *Paired:* both runs use the same seeds (common random numbers).
- *Unpaired:* $K$ alternative runs with independent seeds against $M_{\rm base} = 1000$ base runs.

**Code.**
- `influence.py:template` (paired mean difference), `m7.py:paired_template` (cumulative $K = 1..5$ at $\theta_{\rm ref}$);
- `wp2.py:run_cell_m4` (both designs, `design` = paired / unpaired);
- `influence.py:band_contributions` (scale-band decomposition of $I\hat\Delta$).

**Status.** The influence map is the standard sensitivity of a posterior mean. Its use with templates is SOURCED from CLAUDE.md §2 and the proposal §2. Prediction from the **fit residual** instead of a template is excluded by (T8).

**Estimator (a), covariance form:**

$$
I_a = \operatorname{Cov}_{q(\theta\mid s)}\big(\theta,\; s(\theta)\big)\,C^{-1}, \tag{T12}
$$

**Symbols.** $s(\theta)$ is a forward simulation at a posterior draw $\theta$ (512 draws in M4; 20,000–80,000 in the controls).

**Notation.** CLAUDE.md §2 writes this as $\operatorname{Cov}_q(\theta, C^{-1/2}s)$, i.e. in whitened coordinates. Propagating a whitened template gives the same $\hat b$: $\operatorname{Cov}(\theta, C^{-1/2}s)\,C^{-1/2}\Delta = \operatorname{Cov}(\theta,s)\,C^{-1}\Delta$.

**Code.** `influence.py:influence_covariance`.

**Status.** Standard for a Gaussian likelihood (`yantovskibarth2026`, §2, as attributed in CLAUDE.md §2 and §3e). The condition of a $\theta$-independent $C$ is derived here (3.A.5) and was not checked against the paper. M4c tested the assumption (`results/summary/m4c_ladder.csv`, CLAUDE.md §3e).

**Estimator (b), finite-difference Jacobian:**

$$
(I_b)_{:,j} = \frac{\mathbb E_q[\theta\mid s_0 + h_j e_j] - \mathbb E_q[\theta\mid s_0 - h_j e_j]}{2h_j}, \tag{T13}
$$

**Symbols.** $2d$ posterior evaluations with 2,000 samples each, at the reference summary $s_0$.

**Code.** `influence.py:influence_jacobian`.

**Status.** Standard central difference. It is exact for the map the NPE actually implements, up to Monte Carlo and step error.

**Map comparison** (headline metric from m5-fix D3):

$$
\frac{\|(I_a - I_b)\,C^{1/2}\|_F}{\|I_b\, C^{1/2}\|_F}. \tag{T14}
$$

**Code.** `influence.py:whitened_map_difference`.

**Status.** Project definition (CLAUDE.md §3f D3).

### 3.3.2 Baselines, error and the unpaired floor

$$
\hat b^{\rm direct} = \frac1K\sum_{i}\Big(\mathbb E_q[\theta\mid s^{\rm alt}_i] - \mathbb E_q[\theta\mid s^{(0)}_i]\Big)/\sigma, \qquad
\hat b^{\rm Fisher} = F^{-1}J^\top C^{-1}\hat\Delta_K/\sigma, \qquad
\varepsilon = \frac{\|\hat b - b\|}{\|b\|}. \tag{T15}
$$

**Symbols.** The truth $b$ is the mean paired difference of posterior means over 200 realisations, in $\sigma$ units. The norm runs over $(\ln A, n)$. The "band" is $0.1 \le \|b\| \le 1$.

**Code.** `influence.py:direct_shift`, `influence.py:fisher_prediction`, `influence.py:relative_error`; case-level assembly in `wp2.py:run_cell_m4`.

**Status.**
- The Fisher baseline is `amara2008` (standard).
- The direct baseline and the relative error are project definitions (CLAUDE.md §2, PLAN M4).

**Unpaired noise floor:**

$$
\operatorname{sd}\big(\hat b_k\big) \approx \frac{1}{\sqrt K}, \qquad \mathbb E\,\varepsilon \;\gtrsim\; \frac{1}{|b|_\sigma\sqrt K}, \tag{T16}
$$

$|b|_\sigma$ is the bias in posterior-s.d. units. The 0.25 bar therefore needs $|b|_\sigma \gtrsim 4/\sqrt K$.

**Code.** Measured by `wp2.py:error_by_bin` and `wp2.py:a1_floor_table`, in `results/summary/m4b_error_by_b_bin_unpaired.csv` and `m4b_a1_noise_floor.csv`.

**Status.** Derived here (3.A.6). It was pre-registered in PLAN.md M4b (a).

**Empirical check.** The A1 floor has a per-component s.d. of 0.98–1.03, 0.44–0.47 and 0.21–0.22 at $K = 1, 5, 25$ (SOURCED: CLAUDE.md §3f D1, `m4b_a1_noise_floor.csv`), which is $1/\sqrt K$.

### 3.3.3 First-order flag v2

$$
\text{flag} = \mathbb 1\Big[\|\hat b^{\rm direct} - \hat b^{(b)}\| > 0.25\,\|\hat b^{(b)}\|\Big], \qquad \text{genuine failure} = \mathbb 1\Big[\|I_b\,d_{\rm true} - b\| > 0.25\,\|b\|\Big]. \tag{T17}
$$

**Symbols.** $d_{\rm true}$ is the noise-free template. The flag measures the gap between the full NPE response and its linearisation, i.e. the second-order term.

**Code.** `wp2.py:flag_v2_table`.

**Status.** Project definition (CLAUDE.md §3d, §3e). The rule "hit ≥ 0.8 at false alarms ≤ 10%" is in `docs/M7_protocol_DRAFT.md` §4.4.

**Why it is paired-only** (INFERRED, CLAUDE.md §3e). The gap is quadratic in the whole template. An unpaired template carries noise of order $\sigma/\sqrt K$, whose own curvature term dominates the gap.

---

## 3.4 Neural posterior estimation and calibration

**Estimator:**

$$
\hat\phi = \arg\max_\phi\ \mathbb E_{\theta\sim\pi,\ x\sim P^{(0)}_\theta}\big[\ln q_\phi(\theta\mid s(x))\big], \qquad q_{\rm ens}(\theta\mid s) = \frac13\sum_{i=1}^3 q_{\phi_i}(\theta\mid s). \tag{T18}
$$

**Symbols.**
- $q_\phi$ is a masked autoregressive flow on the log summary: sbi 0.28.1, $5\times10^4$ prior simulations, early stopping.
- For the CNN, a zuko MAF on $z$ is trained jointly with the CNN.
- The ensemble is the equal-weight mixture of 3 seeds.

**Code.** `npe.py:train_npe`, `npe.py:EnsemblePosterior`, `nets.py:train_cnn`, `nets.py:CnnPosterior`. Box-projected sampling for remedies: `m7.py:BoxEnsemble`.

**Status.** Standard. NPE is surveyed in `cranmer2020` (abstract read), and the software is `tejerocantero2020` (verified, not read).

**HPD credibility and coverage:**

$$
f_i = \Pr_{\theta\sim q(\cdot\mid s_i)}\big[q(\theta\mid s_i) > q(\theta^*_i\mid s_i)\big], \qquad \mathrm{cov}(c) = \frac1n\sum_i \mathbb 1[f_i \le c], \qquad \mathrm{se} = \sqrt{c(1-c)/n}. \tag{T19}
$$

**Symbols.** $\theta^*_i$ is the generating value, estimated from 1,000 posterior samples. A truth outside the prior box has density 0 and $f = 1$, i.e. it is not covered.

**Code.** `npe.py:calibration` (f_hpd; also SBC ranks and TARP), `npe.py:coverage`, `npe.py:coverage_report`, `m7.py:evaluate`.

**Status.** Standard Monte Carlo HPD coverage; no verified reference (the TARP and SBC papers were unreachable in P1). The acceptance criteria are in CLAUDE.md §3c.

**Error metric and the noise floor of a calibrated posterior mean:**

$$
e = \frac{1}{p}\sum_{k=1}^{p}\frac{|\mathbb E_q[\theta_k\mid s] - \theta^*_k|}{\sigma_k}, \qquad \mathbb E\,e = \sqrt{2/\pi} = 0.798 \ \ \text{for a calibrated Gaussian posterior.} \tag{T20}
$$

**Symbols.** $\sigma_k$ is the s.d. of the unchanged ("none") posterior at the mean base-simulator summary at $\theta^*$. It is the same unit for every remedy (CLAUDE.md §3k).

**Code.** `m7.py:evaluate` (signed error $(\text{mean}-\theta^*)/\sigma$; scripts take the mean of absolute values).

**Status.** Derived here (3.A.7).

**Empirical check** (SOURCED: `results/summary/m7_dev_noise_floor.csv`). The matched-A1 error is 0.775–0.857 per cell. Every cell's interval contains 0.798, and the pooled value is 0.801 [0.772, 0.828].

**Consequence** (derived in 3.A.7; tested in `tests/test_m7.py`). For a shift $b \gg 1$, removing the shift lowers the error by $|b| - 0.798$, not by $|b|$. This is the erratum to §3k's prediction 2.

---

## 3.5 Remedies (M7)

**Widen.** The same architecture is retrained on the 3× box (T1) and used as a 3-seed mixture.
- **Code:** `configs/m7_npe3x.yaml` and `scripts/train_npe.py`; evaluated in `scripts/run_m7_dev.py`.
- **Status:** project remedy (CLAUDE.md §3k).

**Template-corrected posterior:**

$$
q_c(\theta\mid x) = q\big(\theta \,\big|\, s(x) - \hat\Delta_K(\theta_{\rm ref})\big), \qquad \theta_{\rm ref} = \mathbb E_q[\theta\mid s(x)]\ \ \text{(one step, primary)}, \qquad K = 5. \tag{T21}
$$

**Symbols.** $\hat\Delta_K$ is the paired template (T11) of the assumed discrepancy, at amplitude $m$. The M7 secondary analysis uses $\theta_{\rm ref} = \theta^*$ (the oracle).

**Code.** `m7.py:paired_template`; correction and evaluation in `scripts/run_m7_dev.py`.

**Status.** Project remedy (CLAUDE.md §3k).

**Residual bias and floor.** These are the verdict statistics of §3k Part B and §3m:

$$
\rho_g = \Big\|\frac1R\sum_{r=1}^{R}\frac{\mathbb E_{q_c}[\theta\mid x_{g,r}] - \theta^*_g}{\sigma}\Big\|, \qquad \text{excess}_g = \rho_g - \mathrm{floor}, \tag{T22}
$$

**Symbols.**
- $g$ is a group (cell or unit, $\theta_0$, profile, amplitude) and $R = 40$ realisations.
- The **floor** is the same statistic for the matched A1 group (no discrepancy, no correction). It is pooled in M7 and cell-matched in M7b.

**Code.** `scripts/diagnostics/m7_44_stats.py` (M7 dev values), `scripts/m7_partB_verdicts.py` (M7 verdicts), `scripts/run_m7b_heldout.py:stats_from` (M7b).

**Status.** Project definition (`docs/M7_protocol_DRAFT.md` §4.4; CLAUDE.md §3m).

**Trust mixture:**

$$
q_p(\theta\mid x) = p\,q\big(\theta\mid s - \hat\Delta_5(\theta_{\rm ref})\big) + (1-p)\,q(\theta\mid s), \qquad \mathbb E_{q_p}[\theta] = p\,\mathbb E_{q_c}[\theta] + (1-p)\,\mathbb E_{q}[\theta]. \tag{T23}
$$

**Code.** `m7.py:mixture_remedy`. It takes the first $\mathrm{round}(pS)$ samples of $q_c$ and $S - \mathrm{round}(pS)$ of $q$; the HPD credibility uses the mixture density.

**Status.** Project remedy (CLAUDE.md §3k addendum). It is closely related to averaging predictive distributions, but **not** stacking as defined in `yao2018`: here $p$ is a trust prior, not weights fitted to data. INFERRED; `yao2018` is verified but not read, and the relation is only noted here, not used.

**Harm, gain and break-even trust:**

$$
\mathrm{harm}_{A1} = \bar e_{A1}(q_c) - \bar e_{A1}(q), \qquad \mathrm{gain}_{D1} = \bar e_{D1}(q) - \bar e_{D1}(q_c), \qquad p^* = \frac{\mathrm{harm}_{A1}}{\mathrm{harm}_{A1} + \mathrm{gain}_{D1}}, \tag{T24}
$$

**Symbols.** $\bar e$ is the mean error (T20) over a class. D1 is the discrepant data with its own template, and A1 the matched undiscrepant data corrected with the same template.
- $p^* = 0$ if harm ≤ 0, and $p^*$ is undefined if gain ≤ 0.
- Correcting lowers the expected error exactly when the trust probability $p$ that the discrepancy is present exceeds $p^*$.

**Code.** `m7.py:pstar`.

**Status.** Derived here (3.A.8).

**Why $p = 0.5$: minimax, and calibrated at every evaluation mix when harm and gain mirror each other.** Consider the *mirror model*: an exact paired template, a locally linear response, and Gaussian posteriors of fixed shape whose noise is symmetric about the truth. Then:

1. $p^* = \tfrac12$;
2. $\max_{\pi\in[0,1]}\big[\pi\,\bar e_{D1}(q_p) + (1-\pi)\,\bar e_{A1}(q_p)\big]$ is minimised at $p = \tfrac12$;
3. $q_{1/2}$ has the same HPD coverage on D1 and on A1, hence the same coverage at every evaluation mix $\pi$. It is calibrated at every $\pi$ because it is exact at $\pi = \tfrac12$.

**Status.** Derived here (3.A.9).

**Empirical check** (SOURCED: `results/summary/m7_mix_M4_grid.csv`, CLAUDE.md §3k addendum).
- On dev, the $p = 0.5$ mixture's HPD68/95 error lies between −0.005 and −0.001 at every $\pi$.
- On the held-out family the registered row failed: max |coverage error| 0.0477 (`results/summary/m7_partB_verdicts_dev_heldout.csv`; final).
- With amplitude-free copies collapsed (EXPLORATORY) the value is 0.0168 (`results/summary/m7b_s4_0_collapsed.csv`).
- The failures concentrate in pixel operators, where the mirror assumption (exact template) fails (EXPLORATORY diagnostics, CLAUDE.md §3k).

---

## 3.6 Template sensitivity and the iterated template (M7b)

**Template sensitivity:**

$$
A_{jk} = \Big(\Pi\,\frac{\partial\Delta}{\partial\theta_k}\Big)_j\frac{\sigma_k}{\sigma_j}, \qquad D = \|A\|_2, \qquad \frac{\partial\Delta}{\partial\theta_k}\approx\frac{\bar\Delta(\theta_0+\sigma_k e_k) - \bar\Delta(\theta_0-\sigma_k e_k)}{2\sigma_k}. \tag{T25}
$$

**Symbols.**
- $\bar\Delta$ is the mean over $K = 100$ paired runs, with the same seeds at every point.
- $\Pi$ is computed at $\theta_0$, with a Hartlap-corrected $C$.
- $D$ is the largest shift of the absorbed template bias, in $\sigma_j$, per $\sigma_k$ of error in $\theta_{\rm ref}$. $D_{\max}$ is the maximum over the five M7 $\theta_0$.

**Code.** `m7.py:template_sensitivity` (with a 90% bootstrap over the $K$ runs).

**Status.** Project definition (CLAUDE.md §3l, stage 1).

**One-step error and the iteration:**

$$
\theta_{\rm ref}^{(0)} = \mathbb E_q[\theta\mid s], \qquad \theta_{\rm ref}^{(t+1)} = \mathbb E_q\big[\theta \,\big|\, s - \hat\Delta_K(\theta_{\rm ref}^{(t)})\big], \qquad \|\epsilon^{(t)}\| \lesssim D^{\,t}\,\|b\|\ \ (\epsilon^{(t)} = \text{error of }\theta_{\rm ref}^{(t)}\text{ due to }\theta_{\rm ref},\ \sigma\text{ units}). \tag{T26}
$$

**The rule as coded.** The one-step residual is $\approx D\|b\|$. The iteration stops at $\max_j|\Delta\theta_{{\rm ref},j}|/\sigma_j < 0.1$ or after 5 corrections; an observation that has not converged keeps its last iterate.

**Code.** `m7.py:iterate_template`.

**Status.** Derived here (3.A.10): a linearisation plus a contraction (Banach fixed-point) argument. The assumptions are:
- (i) the map $\theta_{\rm ref}\mapsto\mathbb E_q[\theta\mid s-\hat\Delta(\theta_{\rm ref})]$ is a contraction, with Lipschitz constant $D_{\rm path} < 1$ on a region containing the whole path, not only at $\theta_0$;
- (ii) the posterior-mean response to a summary shift is $\approx\Pi$ (linear, efficient summary);
- (iii) template and NPE Monte Carlo noise is small compared with $D^t\|b\|$.

**Where it breaks** (SOURCED: CLAUDE.md §3l stage 3b, `results/summary/m7b_s3b_pt_T20.csv`).
- For the dev operator Pt ($D$ up to 0.79, with a wide spread across $\theta_0$), 20 corrections did worse than 5: the population residual went from 0.207 at $t = 5$ to 0.255 at $t = 20$, against an oracle of 0.154.
- In 7 of 13 cells $D_{\max}^{20}\|b\| \le 0.1$ predicted success, yet the cells missed the floor + 0.05 bar.
- INFERRED reading: when (i) fails because $D$ is large and varies with $\theta$, the iteration converges to a fixed point of the non-linear map that is not $\theta^*$. The bound $D^t\|b\|$ holds only for the first 2–4 corrections, where the linear picture is still valid.

**Gate and its observable version:**

$$
P = D_{\max}^{5}\ \mathrm{median}_g\,\|b_g\|, \qquad \hat P = D_{\max}^{5}\ \mathrm{median}_g\,\hat b_g, \qquad \hat b_g = \Big\|\frac1R\sum_r\frac{\theta_{\rm iter}(x_{g,r}) - \theta_{\rm none}(x_{g,r})}{\sigma}\Big\|. \tag{T27}
$$

**Symbols.**
- The median runs over a unit's population groups; $T = 5$ is the number of corrections.
- The claim is limited to units with $P \le 0.1$ and bias ≤ 10σ; units outside are registered as predicted failures. SOURCED: user decisions of 30 Dec, CLAUDE.md §3m.
- $\hat P$ needs no truth.

**Code.**
- $P$: `scripts/run_m7b_heldout.py:job` (phase 1, with $D_{\max}$ from `m7.py:template_sensitivity`).
- $\hat P$: `scripts/diagnostics/m7b_diag.py` (EXPLORATORY).

**Status.** $P$ is the 3.A.10 bound evaluated at $t = 5$ with $D_{\max}$ in place of $D_{\rm path}$: derived here, heuristic.

**Empirical check** (EXPLORATORY: `results/summary/m7b_diag_b_units.csv`, CLAUDE.md §3m). $P$ and $\hat P$ agree in all 82 units with a $P$ (Spearman 1.000). INFERRED: this is mostly because $D_{\max}^5$ spans orders of magnitude.

---

## 3.7 Statistics used in the verdicts

**Cluster bootstrap with percentile intervals:**

$$
\hat\vartheta^{*}_b = \vartheta\big(\{\text{clusters resampled with replacement}\}\big),\ b = 1..B, \qquad \text{CI}_{1-\alpha} = \big[Q_{\alpha/2}(\hat\vartheta^*),\ Q_{1-\alpha/2}(\hat\vartheta^*)\big]. \tag{T28}
$$

**Code.**
- **M7 mixture** (95%): clusters are (cell, $\theta_0$, realisation), stratified by cell, $B = 2000$. `scripts/make_m7_mixture_summary.py:main`.
- **M7b** (90%): within each (unit, $\theta_0$) group the 40 realisations are resampled, and the matched A1 copy uses the same indices, $B = 1000$. `scripts/run_m7b_heldout.py:summarize` and `stats_from`.
- **Case bootstrap** (95%): `m7.py:case_bootstrap`. M6 scenario bootstrap: `regimes.py:bootstrap_mean`.

**Status.** Standard nonparametric bootstrap; no verified reference.

**Upward bias of a resampled group-mean norm near zero.** For $\hat m = m + \eta$ with $\eta$ zero-mean noise,

$$
\mathbb E\|\hat m\| \ \ge\ \|m\|, \qquad \mathbb E\|\hat m\|^2 = \|m\|^2 + \operatorname{tr}\operatorname{Cov}(\eta), \tag{T29}
$$

The bootstrap applies the same inequality once more, $\mathbb E^*\|\hat m^*\|\ge\|\hat m\|$. Near $\|m\| = 0$ the bootstrap distribution of an excess (norm − floor) therefore shifts upward, and a percentile interval can exclude its own point estimate.

**Example** (SOURCED: `results/summary/m7b_heldout_phase2_claims.csv`, CLAUDE.md §3m). The held-out C1 statistic is 0.0003 with 90% interval [0.0012, 0.0202]. The point estimate decides, as registered.

**Status.** Derived here (3.A.11).

**Wilson interval:**

$$
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + z^2/n}, \qquad z = 1.96. \tag{T30}
$$

**Code.** `regimes.py:wilson`; `scripts/diagnostics/m7_partB_diagnostics.py:wilson`.

**Status.** Standard; no verified reference.

**Where it is used.**
- In M6 it is reported but **not used for inference**, because treating the 4,000 datasets of a batch as independent makes it 20–70× too narrow (CLAUDE.md §3i). The scenario bootstrap is used instead.
- It gives the CNN flag hit-rate interval [0.08, 0.64] (EXPLORATORY, §3k diag f).

**Spearman rank correlation** ($\rho$ = the Pearson correlation of ranks).

**Code.** `scipy.stats.spearmanr`, called in `scripts/run_m7b_heldout.py:summarize` (the M7b secondary statistic), `scripts/m7b_b_D.py`, `scripts/m7b_s3ac.py` and `scripts/diagnostics/m7b_diag.py`.

**Status.** Standard; no verified reference. It is never a verdict statistic: "secondary, not a verdict" (CLAUDE.md §3m).

---

## Appendix 3.A Derivations (all "derived here"; INFERRED)

**3.A.1 Gamma law of the binned spectrum (T2).**
1. For a Gaussian field, each half-plane Fourier mode has independent real and imaginary parts $\sim N(0, P(k)/2)$ in the normalisation of `fields.py`. Hence $|\delta_{\mathbf k}|^2 = P(k)\,E_{\mathbf k}$ with $E_{\mathbf k}\sim\mathrm{Exp}(1)$, independent across half-plane modes.
2. A sum of $n_b$ independent $\mathrm{Exp}(1)$ variables is $\mathrm{Gamma}(n_b, 1)$.
3. If $P$ is constant on the bin, $\hat P_b = \frac{P_b}{n_b}\sum E_{\mathbf k}\sim P_b\,\mathrm{Gamma}(n_b, 1/n_b)$.
4. On the lattice, `GridBins.sample` draws $\sum_{\mathbf k}P(k)E_{\mathbf k}/n_b$ exactly, without the constant-$P$ step. Its mean is $\mu_b$ and its variance $\sum P^2/n_b^2$ (`GridBins.var`). ∎

**3.A.2 Area independence of $\gamma^2$, and $\gamma^2_M\le\gamma^2$ (T9).**
1. Take a summary averaged over $n$ independent patches, so that $C = C_1/n$ with $C_1$ fixed, and a discrepancy $\Delta$ fixed in the mean. Then $F = nJ^\top C_1^{-1}J$ and $\sigma_k \propto n^{-1/2}$.
2. $\Pi = F^{-1}J^\top C^{-1}$ does not depend on $n$, so $\Pi\Delta$ is fixed and $b_k = (\Pi\Delta)_k/\sigma_k\propto n^{1/2}$.
3. Likewise $\lambda = \Delta_\perp^\top C^{-1}\Delta_\perp \propto n$.
4. Hence $\gamma^2 = \lambda/\max_k b_k^2$ does not depend on $n$.
5. For the inequality, write $\delta\theta = \theta^\dagger - \theta_0$. Apply Cauchy–Schwarz in the inner product $\langle u, v\rangle_F = u^\top F v$ to $u = F^{-1}e_k$ and $v = \delta\theta$:
$$\delta\theta_k^2 = \big(e_k^\top\delta\theta\big)^2 = \langle F^{-1}e_k,\ \delta\theta\rangle_F^2 \le \big(e_k^\top F^{-1}e_k\big)\big(\delta\theta^\top F\delta\theta\big) = \sigma_k^2\,\delta\theta^\top F\delta\theta.$$
6. So $b_k^2 = \delta\theta_k^2/\sigma_k^2 \le \delta\theta^\top F\delta\theta$ for every $k$, hence $\max_kb_k^2\le\delta\theta^\top F\delta\theta$ and $\gamma^2_M\le\gamma^2$. Equality holds when $\delta\theta\propto F^{-1}e_k$.
7. The code guard is `tests/test_geometry.py:test_gamma2_M_not_above_gamma2`.
8. The exact (non-linear) $\lambda$ and $b$ follow the same scaling to leading order. The pilot shows 0.0285 at $L = 250$ and 0.0268 at $L = 2000$ (CLAUDE.md §3).
9. At fixed pixel size, M2 found that $\gamma^2$ is *not* area-independent, because the lower cutoff $2k_f$ moves with $L$ and the analysis range therefore changes with $n$ (CLAUDE.md §3b; H1 in reference/proposal.md l.62). That is why the corrected test M2c fixes $k\in[0.49, 5]$. ∎

**3.A.3 The requirement (T10).**
1. Suppose that under the null the GoF statistic is $\chi^2_\nu$, and under a discrepancy it is $\chi'^2_\nu(\lambda)$.
2. Power $\beta$ at level $\alpha$ requires $\lambda \ge \lambda_\beta$, where $\lambda_\beta$ solves $\Pr[\chi'^2_\nu(\lambda_\beta) > \chi^2_{\nu,1-\alpha}] = \beta$.
3. A bias of size $|b| = b_{\rm tol}$ comes with $\lambda = \gamma^2 b_{\rm tol}^2$, by the definition of $\gamma^2$, taking $\max_k b_k = b_{\rm tol}$.
4. Protection therefore needs $\gamma^2 \ge \lambda_\beta/b_{\rm tol}^2$.
5. With $\nu = 18$, $\alpha = 0.05$: $\lambda_{0.5} = 11.73$ and $\lambda_{0.9} = 25.16$, computed with `evidence.py:lambda_beta_chi2`. With $b_{\rm tol} = 0.3$ this gives 130.3 and 279.5. ∎

**3.A.4 Residual identity (T8).**
1. With $\delta = \ln P^* - \ln P_{\theta_0}$ and $\ln P_\theta = g^\top\theta$, the residual at $\theta^\dagger$ is $r = \delta - g^\top(\theta^\dagger - \theta_0)$.
2. Apply the linear operator $L(v) = F^{-1}\sum_b N_b g_b v_b$. Then $L(\delta) = b_{\rm lin}$, and $L(g^\top x) = F^{-1}\big(\sum_bN_bg_bg_b^\top\big)x = x$.
3. Hence $L(r) = b_{\rm lin} - (\theta^\dagger - \theta_0)$, exactly (in $\theta$ units; divide by $\sigma$ for standardised units). Code guard: `tests/test_geometry.py:test_residual_identity`. ∎

**3.A.5 Estimator (a) (T12).**
1. Let $q(\theta\mid s)\propto\pi(\theta)\,p(s\mid\theta)$. Differentiating $\mathbb E_q[\theta\mid s] = \int\theta\,\pi\,p\,d\theta\big/\int\pi\,p\,d\theta$ under the integral gives
$$\partial_s\mathbb E_q[\theta\mid s] = \mathbb E_q[\theta\,\partial_s\ln p(s\mid\theta)^\top] - \mathbb E_q[\theta]\,\mathbb E_q[\partial_s\ln p^\top] = \operatorname{Cov}_q\big(\theta,\ \partial_s\ln p(s\mid\theta)\big).$$
2. For $p(s\mid\theta) = N(\mu(\theta), C)$ with $C$ independent of $\theta$, the score is $\partial_s\ln p = -C^{-1}(s-\mu(\theta))$. Given $s$, the term $-C^{-1}s$ is constant, so $I = \operatorname{Cov}_q(\theta, \mu(\theta))\,C^{-1}$.
3. A forward simulation $s(\theta) = \mu(\theta) + \eta$ with $\eta$ independent of $\theta$ has $\operatorname{Cov}(\theta, s(\theta)) = \operatorname{Cov}(\theta,\mu(\theta))$. This gives (T12).
4. If $C$ depends on $\theta$ or the likelihood is not Gaussian, extra terms appear. The M4c ladder separates the two cases (`m4c_ladder.csv`, CLAUDE.md §3e). ∎

**3.A.6 Unpaired floor (T16).**
1. Unpaired, $\hat\Delta_K = \bar s^{\rm alt}_K - \bar s^{(0)}_{M}$ carries noise with covariance $C/K + C/M \approx C/K$ for $M = 1000 \gg K$.
2. Propagated by $I\approx\Pi$, valid for an efficient summary, the noise of $I\hat\Delta_K$ has covariance $\Pi C\Pi^\top/K = F^{-1}/K$.
3. So each component has s.d. $\sigma_k/\sqrt K$, i.e. $1/\sqrt K$ in $\sigma$ units, independent of the method, since direct, Fisher and both maps are all linear in $\hat\Delta_K$ to first order.
4. The relative error of a bias $|b|_\sigma$ is then of order $1/(|b|_\sigma\sqrt K)$.
5. Paired templates cancel the common noise: the variance of a paired difference is $\operatorname{Var}(s^{\rm alt}-s^{(0)})$ at equal seeds, which is small for a smooth transform of the same realisation. ∎

**3.A.7 Noise floor (T20).**
1. For a calibrated posterior that is Gaussian with s.d. $\sigma$, $\theta^* - \mathbb E_q[\theta\mid s]\sim N(0,\sigma^2)$ given $s$. So $Z = (\mathbb E_q - \theta^*)/\sigma\sim N(0,1)$.
2. Then $\mathbb E|Z| = 2\int_0^\infty z\,\phi(z)\,dz = 2\phi(0) = \sqrt{2/\pi} = 0.7979$. Averaging over the $p$ components keeps the mean.
3. With a shift $b$: $\mathbb E|b+Z| = b\,(2\Phi(b)-1) + 2\phi(b)$, which tends to $|b|$ for $|b|\gg1$. Removing the shift therefore gains $\mathbb E|b+Z| - \mathbb E|Z|\to|b| - 0.798$. ∎

**3.A.8 Break-even trust (T24).**
1. Let $p$ be the probability that the discrepancy is present. The expected change in error from correcting is
$$p\,(-\mathrm{gain}_{D1}) + (1-p)\,\mathrm{harm}_{A1}.$$
2. This is negative iff $p > \mathrm{harm}/(\mathrm{harm}+\mathrm{gain}) = p^*$, for positive harm and gain. ∎

**3.A.9 $p = 0.5$: mirror symmetry, minimax, calibration at every $\pi$.**
1. *Setting.* Work in $\sigma$ units relative to the truth, with one component (the argument is componentwise for diagonal shapes). Let $e\sim N(0,1)$ be symmetric and independent of class, and $\varphi$ the posterior shape, symmetric and the same in every case.
   - D1 (shift $b$, exact template): $q$ is centred at $e + b$ and $q_c$ at $e$.
   - A1 (no shift, the same template applied): $q$ is centred at $e$ and $q_c$ at $e - b$, because the correction moves the mean by $-b$ under linear response.
2. *$p^* = 1/2$.*
   - $\mathrm{harm}_{A1} = \mathbb E|e-b| - \mathbb E|e|$ and $\mathrm{gain}_{D1} = \mathbb E|e+b| - \mathbb E|e|$.
   - These are equal because $e \overset{d}{=} -e$, so $p^* = 1/2$.
3. *Minimax.*
   - By (T23) the mixture mean is at $e + (1-p)b$ under D1 and at $e - pb$ under A1.
   - So $L_{D1}(p) = \mathbb E|e+(1-p)b|$ and $L_{A1}(p) = \mathbb E|e-pb| = \mathbb E|e+pb|$.
   - $c\mapsto\mathbb E|e+c|$ is even and increasing in $|c|$. Hence $L_{D1}$ decreases and $L_{A1}$ increases in $p\in[0,1]$.
   - The worst case over the evaluation mix $\pi$ is $\max(L_{D1}, L_{A1})$, because the loss is linear in $\pi$. Its minimum is at the crossing $L_{D1}(p) = L_{A1}(p)$, i.e. $(1-p)|b| = p|b|$, so $p = 1/2$.
4. *Coverage at every $\pi$.*
   - At $p = 1/2$ the D1 mixture relative to the truth is $\tfrac12\varphi(\cdot - e) + \tfrac12\varphi(\cdot - e - b)$, and the A1 mixture is $\tfrac12\varphi(\cdot - e + b) + \tfrac12\varphi(\cdot - e)$.
   - The reflection $\theta\mapsto-\theta$ together with $e\mapsto-e$ maps one onto the other. HPD credibility of the truth (at 0) is invariant under reflection, and $e$ is symmetric. So $f$ has the same distribution under D1 and A1, and coverage is equal: $\mathrm{cov}_{D1}(c) = \mathrm{cov}_{A1}(c)$.
   - Coverage at mix $\pi$ is $\pi\,\mathrm{cov}_{D1} + (1-\pi)\,\mathrm{cov}_{A1} = \mathrm{cov}_{D1}$, the same for every $\pi$.
   - At $\pi = p = 1/2$ the mixture is the exact posterior over the two-class model (two exact component posteriors weighted by the true class probability; §3k addendum, M2). There coverage is nominal, hence it is nominal at every $\pi$.
5. *When it fails.* Any failure of the assumptions breaks the mirror: an inexact or $\theta$-dependent template (§3.6), a non-linear response, or shape changes. This is the INFERRED explanation of the held-out failure in the pixel families (EXPLORATORY, CLAUDE.md §3k). ∎

**3.A.10 Iterated template (T26).**
1. *Linearise.* Write $\hat\Delta(\theta_{\rm ref}) \approx \Delta(\theta^*) + G(\theta_{\rm ref}-\theta^*)$ with $G = \partial\Delta/\partial\theta^\top$, and assume a posterior-mean response $\approx\Pi$ to summary shifts (assumption ii).
2. The corrected mean is then $\mathbb E_q[\theta\mid s-\hat\Delta(\theta_{\rm ref})] \approx \theta^* + \sigma e - \Pi G(\theta_{\rm ref}-\theta^*)$.
3. In $\sigma$ units, with $\epsilon = (\theta_{\rm ref}-\theta^* - \sigma e)/\sigma$ the part of the reference error not due to noise: $\epsilon^{(t+1)} = -A\,\epsilon^{(t)}$, with $A$ as in (T25).
4. So $\|\epsilon^{(t+1)}\|\le D\|\epsilon^{(t)}\|$ and $\|\epsilon^{(t)}\|\le D^t\|\epsilon^{(0)}\|$.
5. The uncorrected mean has $\epsilon^{(0)} = b$, so the one-step residual is $\approx\|Ab\|\le D\|b\|$.
6. *Banach fixed point.* If $T(\theta) = \mathbb E_q[\theta\mid s-\hat\Delta(\theta)]$ is a contraction with constant $D_{\rm path}<1$ on a closed set that $T$ maps into itself and that contains the iterates, then $T$ has a unique fixed point there and the iterates converge to it geometrically.
7. In the linear model the fixed point is $\theta^*+\sigma e$, the same as the oracle.
8. *Assumption failures.*
   - With $D_{\rm path}\ge1$, or a non-linear $\Delta(\theta)$, the fixed point of the true map can differ from $\theta^*$, or the iteration can fail to settle.
   - Evaluating $D$ only at $\theta_0$ (locality) can miss that. The per-$\theta$ spread of Pt's $D$ (0.49–0.79 at factor 1; CLAUDE.md §3l stage 2) is an example.
   - Template and NPE noise add a floor of order the matched-A1 residual.
9. *The gate.* $P = D_{\max}^5\|b\|$ is the bound at $t = 5$. It is heuristic because $D_{\max}$ is a maximum over five points, not a path Lipschitz constant. ∎

**3.A.11 Norm of a noisy mean (T29).** $\|\cdot\|$ is convex, so Jensen's inequality gives $\mathbb E\|m+\eta\|\ge\|\mathbb E(m+\eta)\| = \|m\|$. Also $\mathbb E\|m+\eta\|^2 = \|m\|^2 + 2m^\top\mathbb E\eta + \mathbb E\|\eta\|^2 = \|m\|^2 + \operatorname{tr}\operatorname{Cov}\eta$. Resampling realisations adds a second, independent noise layer with the same property. The bias is largest relative to $\|m\|$ when $\|m\|\approx 0$. ∎

---

## Symbol table

| Symbol | Meaning | Where |
|---|---|---|
| $\theta = (\ln A, n)$, $\theta_0 = (0,2)$ | parameters, fiducial | T1; `spectra.py:TH0` |
| $k_0 = 1$, $g(k) = (1,-\ln k)$ | pivot (hard-wired), log-tangent | T1; `spectra.py:design` |
| $\Delta_{\rm pix} = 0.4$, $N$, $L = N\Delta_{\rm pix}$, $k_f$ | pixel size, grid size, box, fundamental | T1; `configs/*.yaml` |
| $k_{\max} = 5$, $[2k_f, k_{\max}]$ | analysis range | T1; `spectra.py:lattice` |
| $n_b$, $N_b$, $\mu_b(\theta)$, $\hat P_b$ | lattice / continuum mode count, bin mean, estimate | T2 |
| $x$, $g$ | lognormal map (unit mean per map), Gaussian map | T3 |
| $s$, $z$ | log summary (PS, $\ell_1$, peaks), CNN summary | T4 |
| $P^{(0)}$, $P^*$ | training simulator, data-generating process | T5 |
| $\mu(\theta)$, $J$, $C$, $\Delta$ | mean summary, tangent, covariance, discrepancy | T5 |
| $F$, $\Pi$, $\sigma_k$ | Fisher matrix, projector, posterior s.d. | T6 |
| $\theta^\dagger$, $b$, $b_{\rm lin}$, $b_{\rm res}$ | pseudo-true value, standardised bias, first-order bias, residual-propagated | T6–T8 |
| $\Delta_\perp$, $\lambda$, $n$ | detectable residual, noncentrality, mode/patch count | T6, T9 |
| $\gamma^2$, $\gamma^2_M$, $\gamma^2_{\rm req}$ | detectability, Fisher-norm version, requirement (130/280) | T9, T10 |
| $\lambda_\beta$, $\nu$, $\alpha$, $\beta$, $b_{\rm tol}$ | power noncentrality, dof (18), level, power, tolerance (0.3) | T10 |
| $I$, $I_a$, $I_b$ | influence map, covariance / Jacobian estimators | T11–T13 |
| $\hat\Delta_K$, $K$, $\theta_{\rm ref}$ | template from $K$ runs, reference point | T11, T21 |
| $\hat b$, $\varepsilon$, band | predicted bias, relative error, $0.1\le\|b\|\le1$ | T11, T15 |
| $q$, $q_{\rm ens}$, $q_c$, $q_p$ | NPE posterior, 3-seed mixture, template-corrected, trust mixture | T18, T21, T23 |
| $f_i$, cov$(c)$ | HPD credibility, coverage at level $c$ | T19 |
| $e$ | error in posterior-s.d. units; floor $\sqrt{2/\pi}$ | T20 |
| $\rho_g$, floor, excess | group residual bias norm, matched-A1 value, difference | T22 |
| $p$, $\pi$, $p^*$ | trust weight, evaluation mix, break-even trust | T23, T24 |
| harm$_{A1}$, gain$_{D1}$ | error change on A1 / D1 from correcting | T24 |
| $A$, $D$, $D_{\max}$, $D_{\rm path}$ | template sensitivity matrix, its spectral norm, max over $\theta_0$, path Lipschitz constant | T25, T26 |
| $\epsilon^{(t)}$, $T$ | reference error after $t$ corrections, number of corrections (5) | T26 |
| $P$, $\hat P$, $\hat b_g$ | gate, observable gate, observable bias | T27 |
| $B$, $Q_a$ | bootstrap replicates, percentile | T28 |
