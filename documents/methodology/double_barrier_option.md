# Double knock-out put — test case 2 of the master note

> Math rendering: open in a Markdown+KaTeX/MathJax renderer for rendered equations.

Test case 2 of the master note (*Test cases*, item 2: "double barrier (two faces, two corners)").
Preparation document: `cas_test_2_double_barriere.tex` (outside this repository). Code:

| Object | Location |
|---|---|
| Estimator of mode E, collocation mixture, boundary samplers of mode P | `learning_option_pricing/pricing/double_barrier.py` |
| Reference price $V$ (image series) | `learning_option_pricing/pricing/double_barrier_reference.py` (verbatim copy, provenance header) |
| Tests | `test/pricing/test_double_barrier.py` |
| Experiment script | `experiments/python_scripts/exp_barrier_option/double_knock_out_put.py` |

## 1. Problem

Let $0<B_d<B_u<K$, $r\in\mathbb R$, $\sigma>0$, $T>0$, $\Omega=(B_d,B_u)$, and let $\tau=T-t\in[0,T]$ denote
the time to maturity. The price $V:\overline\Omega\times[0,T]\to\mathbb R$ solves
$\mathcal L^{BS}V=\partial_tV+\tfrac12\sigma^2s^2\partial_{ss}V+rs\,\partial_sV-rV=0$ in $\Omega\times(0,T)$,
with $V(s,T)=g(s)=(K-s)^+$ and $V(B_d,t)=V(B_u,t)=0$. Since $B_u<K$, $g(s)=K-s$ on $\overline\Omega$ and both
corners $(B_d,T)$ and $(B_u,T)$ are conflicting, with jumps $\Delta_d=K-B_d$ and $\Delta_u=K-B_u$.

Canonical contract: $K=1$, $B_d=0.6$, $B_u=0.9$, $\sigma=0.3$, $r=0.03$, $T=1$, so $\Delta_d=0.4$ and
$\Delta_u=0.1$.

## 2. Mode E: two enriched corners

The estimator is $\Phi=E_d+E_u+h+d\,\Psi_\theta$, with $\Psi_\theta$ the ResNet output and

$$
d(s,t)=\frac{\tau\,(s-B_d)(B_u-s)}{B_u-B_d},\qquad
E_i(s,t)=\chi_i(s,t)\,\Delta_i\,\operatorname{erf}(\xi_i),\qquad
\xi_d=\frac{\ln(s/B_d)}{\sigma\sqrt{2\tau}},\quad \xi_u=\frac{\ln(B_u/s)}{\sigma\sqrt{2\tau}}.
$$

The cutoffs are functions of the $\ell^1$ space-time distance to each corner, $r_d=(s-B_d)+\tau$ and
$r_u=(B_u-s)+\tau$:

$$
\chi_i(s,t)=1-\zeta\!\left(\frac{r_i-\delta_0}{\delta_1-\delta_0}\right),
$$

with $\zeta:\mathbb R\to[0,1]$ the $C^\infty$ smooth step of `barrier._smoothstep01` ($\zeta=0$ on
$(-\infty,0]$, $\zeta=1$ on $[1,\infty)$). Radii: $\delta_0=0.05$, $\delta_1=(B_u-B_d)/2=0.15$. The regular
part is

$$
h(s,t)=\pi(s,t)-\chi_d(s,T)\,\pi(B_d,t)-\chi_u(s,T)\,\pi(B_u,t),
$$

with $\pi(\cdot,t)=e^{\tau\nu_c\partial_{xx}}(K-e^{(\cdot)})^+$ evaluated at $x=\ln s$, $\nu_c=\sigma^2/2$ (the
closed-form split profile `PutPayoffGaussianSemigroupExtensionField`). The interior residual
$\mathcal L^{BS}\Phi$ is computed by automatic differentiation of the whole $\Phi$.

**Traces (proven, for every $\Psi_\theta$, when $\delta_1\le B_u-B_d$).** On $s=B_d$: $d=0$; $\xi_d=0$ gives
$E_d=0$; $r_u\ge B_u-B_d\ge\delta_1$ gives $\chi_u=0$, hence $E_u=0$; $\chi_d(B_d,T)=1$ and
$\chi_u(B_d,T)=0$ give $h=0$. The face $s=B_u$ is symmetric. On $t=T$, $B_d<s<B_u$: $d=0$,
$\operatorname{erf}(\xi_i)=1$ and $\pi(B_i,T)=\Delta_i$, so
$\Phi=\chi_d\Delta_d+\chi_u\Delta_u+g-\chi_d\Delta_d-\chi_u\Delta_u=g$. At $\tau=0$ the code returns the limit of
$\operatorname{erf}(\xi_i)$ (1 inside, 0 on the face); training draws $\tau\ge\tau_{\min}>0$.

## 3. Mode P: penalty baseline

$\Phi=\Psi_\theta$, and the objective is

$$
\overline{w\,(\mathcal L^{BS}\Phi)^2}
+\lambda_T\,\overline{w\,(\Phi(s,T)-g(s))^2}
+\lambda_d\,\overline{w\,\Phi(B_d,t)^2}
+\lambda_u\,\overline{w\,\Phi(B_u,t)^2},
\qquad \lambda_T=\lambda_d=\lambda_u=1,
$$

on 1024 boundary points per face and per batch. Each half of the lid is parametrised by the distance
$x\in(0,(B_u-B_d)/2)$ to its corner and each face by $\tau\in(0,T)$; both are drawn from the mixture of the
uniform law and the log-uniform law on $[10^{-6},\ell]$ (`LogUniformMixtureOnInterval`, fraction $0.5$), with
weights $w=u/m$.

## 4. Collocation

Mixture with fixed group sizes (the scheme of the two-asset correlated corner, test case 4), with
$n_f=4096$ points per batch:

- $n_f-2n_c$ points uniform on $\Omega_{\tau_{\min}}=(B_d,B_u)\times\{\tau_{\min}\le\tau\le T\}$, density
  $u=1/((B_u-B_d)(T-\tau_{\min}))$;
- $n_c=\operatorname{round}(p\,n_f)$ points uniform on each triangle
  $\mathcal T_i=\{x_i\ge0,\ \tau\ge\tau_{\min},\ x_i+\tau\le\delta_T\}$, $x_d=s-B_d$, $x_u=B_u-s$, density
  $q=2/(\delta_T-\tau_{\min})^2$.

Defaults: $\tau_{\min}=10^{-6}$, $\delta_T=0.1$, $p=0.25$. With $\bar p=n_c/n_f$ and
$m=(1-2\bar p)u+\bar p\,q\,(\mathbf 1_{\mathcal T_d}+\mathbf 1_{\mathcal T_u})$, the squared residual is weighted by
$w=u/m$, so that the weighted mean is an unbiased estimator of the mean of $(\mathcal L^{BS}\Phi)^2$ under $u$
(the groups have fixed sizes). Canonical values: $w=2$ outside the triangles and $w=6.451494\times10^{-2}$
inside.

## 5. Reference and evaluation

$V$ is the image series `dko_put` of the preparation document, truncated at $|n|\le8$. Levels:
$\tau_k=10^{-6+k/2}$, $k=0,\dots,12$. At the end of training the model is evaluated in the training dtype; $V$ in
float64 at the prices and time to maturity seen by the model (rounded to the training dtype). `--reevaluate` repeats
the evaluation of the restored state in another dtype (Section 7).

**Price grid of level $k$.** 401 uniform points of $[B_d,B_u]$ (faces included), and at each barrier 50 points
uniform in the similarity variable, $\xi_i\in(0,\xi_{\max}]$ with $\xi_{\max}=\min(5,\xi_i(m))$, $m=(B_d+B_u)/2$,
$s=B_de^{\xi\sigma\sqrt{2\tau_k}}$ or $s=B_ue^{-\xi\sigma\sqrt{2\tau_k}}$. The clustered points resolve the corner
layer, of width $\sigma B_d\sqrt{2\tau}=2.5\times10^{-4}$ at $\tau=10^{-6}$, smaller than the uniform
spacing ($7.5\times10^{-4}$).

**Regions.** Whole corridor; the $\ell^1$ corner windows $\{(s-B_d)+\tau\le w\}$ and $\{(B_u-s)+\tau\le w\}$,
$w=0.1$ (non-empty for $\tau_k\le0.1$ only); the complement of both windows.

**Norms**, with $e=\Phi-V$, $R_k$ the trace of a region on level $k$ and $K_R$ the levels where $R_k\neq\emptyset$:

$$
\|e\|_{L^2(R_k)}=\Big(\int_{R_k}e^2\,ds\Big)^{1/2},\qquad
\|e\|_{R}=\Big(\frac{1}{|K_R|}\sum_{k\in K_R}\int_{R_k}e^2\,ds\Big)^{1/2},\qquad
\frac{\big(\sum_k\int_{R_k}e^2\,ds\big)^{1/2}}{\big(\sum_k\int_{R_k}V^2\,ds\big)^{1/2}},\qquad
\max_{R}|e|,
$$

the integrals in $s$ by the trapezoidal rule on the sorted grid points of $R_k$.

**Relative error at $\tau=1$** ($t=0$). On the grid points of the level $\tau=1$ strictly inside the corridor (the
first and last points, the faces as the model sees them, are excluded: there $V=0$ up to the rounding of the grid
and of the image series),

$$
\max_s\frac{|\Phi-V|}{V},\qquad \Big(\int\Big(\frac{|\Phi-V|}{V}\Big)^2\,ds\Big)^{1/2},
$$

the integral by the trapezoidal rule. Recorded as `price.relative_error_at_tau_1` in `summary.yaml`; for a summary
written before this metric existed, `--aggregate` computes it from the saved `evaluation.npz`.

**Boundary violation.** `double_barrier_boundary_constraint_violations` (`learning_option_pricing.pricing.double_barrier`)
returns $\max|\Phi(s,T)-(K-s)^+|$ on the lid and $\max|\Phi(B_d,t)|$, $\max|\Phi(B_u,t)|$ on the faces, in the dtype
of the model, on deterministic grids: for each half of the lid, the distance $x$ to its corner takes the union of a
geometric grid of $[10^{-6},(B_u-B_d)/2]$ and a uniform grid of $(0,(B_u-B_d)/2]$ (2001 points each); for the faces,
$\tau=T-t$ takes the same union on $[10^{-6},T]$ and $(0,T]$. The corners, where the lid and face data disagree, are
excluded, as are the points that round onto a barrier or onto $T$ in the model dtype. Each maximum is also given
outside the corner window ($x>w$, $\tau>w$). Recorded as `boundary_violation` in `summary.yaml` (end of training
and `--reevaluate`). It is the two-barrier analogue of `boundary_constraint_violations` of the one-dimensional pilot.

**Greeks.** $\Delta=\partial_s$ and $\Gamma=\partial_{ss}$ of $\Phi$ (automatic differentiation, evaluation dtype) and
of $V$ (automatic differentiation of the torch backend of `dko_put`, float64), on the strips
$[B_d,B_d+0.05]$ and $[B_u-0.05,B_u]$: per level, 101 uniform points and 50 points uniform in the
similarity variable of the strip's barrier ($\xi_{\max}=\min(5,\xi(\text{far end of the strip}))$). Same norms,
with the strip as the region.

`--aggregate` groups the runs by variant (mode E; mode P for each set of penalty weights) and writes, for each
variant, the interval $[\min,\max]$ over the seeds of every pooled metric
(`comparison_table.md`) and of the maximal absolute error at every level (`comparison_table_by_level.md`).

## 6. Tests (`test/pricing/test_double_barrier.py`, float64)

| Test | Measured (2026-12-05) |
|---|---|
| Traces of $\Phi$, random $\Psi_\theta$ (3 seeds), $\tau\in[10^{-8},1]$ (400 points), lid on 999 points | $\max\lvert\Phi(B_d,t)\rvert=\max\lvert\Phi(B_u,t)\rvert=\max\lvert\Phi(s,T)-g\rvert=0$ |
| `dko_put` with $U=50$ against `reiner_rubinstein_down_and_out_put` on $[B_d,2]$, $\tau\in\{10^{-3},0.1,0.5,1\}$ | $\le4.6\times10^{-16}$ |
| `dko_put` against the values of the preparation document | equal to the printed digits |
| Torch backend of `dko_put` against the numpy backend; its autograd $\Delta$, $\Gamma$ against central differences, $\tau\in\{10^{-4},10^{-2},0.5,1\}$ | values $\le7.5\times10^{-16}$; smallest difference-quotient discrepancy / scale $\le4.5\times10^{-6}$ ($\Gamma$, $\tau=10^{-4}$) |
| Autograd residual of $\Phi$ against central differences, $\tau\in\{10^{-3},10^{-2},0.1,0.5,0.9\}$ | ratio of the errors at steps $(2,1)\times10^{-5}$: $4.005$; error at the finer step $/\max\lvert\mathcal L^{BS}\Phi\rvert=4.9\times10^{-6}$ |
| Collocation mixture, $2\times10^5$ points | $\overline w=1.00008$ (5 standard errors: $0.011$) |
| Smoke test of the script, modes E and P | artefacts written; mode E: $\lvert\Phi\rvert=0$ on both faces at every level |
| Smoke test, `--reevaluate` in float64 | `evaluation_float64/` written with the same metric keys; `evaluation.npz` of the run unchanged |
| Relative error at $\tau=1$ on a synthetic level of 7 points | the two face points excluded; maximum and trapezoidal $L^2$ norm equal to the direct computation |

## 7. Script

```
python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --mode E --seed 0 --num-threads 4
python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --mode P --seed 0 --num-threads 4
python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --replot <run_dir>
python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --aggregate <run_dir> ...
python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --reevaluate <run_dir> ... --evaluation-dtype float64
```

Adam (learning rate $0.01$, decay $0.85$ every 2000 iterations up to 10000, then every 5000), 50000 iterations
by default; restored state at the minimum of the validation loss (65536 fixed interior points of the
collocation mixture, plus 8192 fixed points per face in mode P), evaluated every 1000 iterations. Seeds are
derived from `--seed` by role (`model_initialisation`, `collocation_sampler`, `boundary_sampler`,
`validation_set`, `boundary_validation_set`), so modes E and P share the initial network and the
collocation batches at the same master seed.

Run directory `data/double_knock_out_put/<timestamp>_mode<E|P>_iters<N>_seed<k>_..._<dtype>/`:
`training.log`, `metadata.yaml`, `checkpoint.pt` (resume with `--resume --out-dir <run_dir>`),
`history.yaml`, `evaluation.npz` (grids, $\Phi$, $V$), `greeks.npz`, `summary.yaml`, `models/model_best.pt`,
`models/model_last.pt`, `figures/`. `--replot` rebuilds the figures from `history.yaml`, `evaluation.npz` and
`summary.yaml`; `--aggregate` writes `comparison_summary.yaml` and the figure of the errors by level of
both modes from the `summary.yaml` files; the tables and the figure state the evaluation dtype.

`--reevaluate` loads `models/model_best.pt`, converts the weights to `--evaluation-dtype`, and evaluates $\Phi$, its
Greeks and the grids in that dtype with the functions of Section 5 ($V$ stays in float64). It writes
`<run_dir>/evaluation_<dtype>/` (`reevaluation.log`, `evaluation.npz`, `greeks.npz`, `summary.yaml` with the key
`evaluation_dtype`) and does not modify the training artefacts. These folders can be passed to `--aggregate`.

## 8. Diagnostic: mode E without its network term

`experiments/python_scripts/exp_barrier_option/diagnostic_scripts/double_barrier_extension_without_network_against_mode_e_runs.py`
evaluates $\Phi_0 = E_d + E_u + h$, the trial solution of mode E with $\Psi_\theta \equiv 0$ (the ETCNN of
mode E with $g_1 = 0$), against `dko_put` with the evaluation functions of the script of Section 7 (same
grids, strips and corner windows), in float32 and in float64. At each requested level $\tau$ it records the
maximal absolute error of the price in each corner window and of $\Delta$ and $\Gamma$ on each strip, for
$\Phi_0$ and for the trained mode-E runs (from their `summary.yaml`), and the maximum over the same region of
$|\Phi_\theta - \Phi_0|$ and of the difference of the Greeks, i.e. of $d\,\Psi_\theta$ and of its first two
derivatives in $s$ (from `evaluation.npz` and `greeks.npz`). It also records, for every run, the grid point
$(s, \tau)$ of the maximal absolute price error outside both corner windows.

```
python3 experiments/python_scripts/exp_barrier_option/diagnostic_scripts/double_barrier_extension_without_network_against_mode_e_runs.py \
    --run-dirs data/double_knock_out_put/<timestamp>_modeE_* --num-threads 4 [--evaluation-dtype float64]
```

With `--evaluation-dtype float64`, the run artefacts are read from `<run_dir>/evaluation_float64/` and the
network term is computed against $\Phi_0$ in float64; the columns of $\Phi_0$ in both dtypes are always reported.

Outputs in `data/double_barrier_extension_without_network_against_mode_e_runs/<timestamp>/`: `diagnostic.log`,
`extension_without_network.npz`, `summary.yaml`, `table.md` (`--replot <out_dir>` rebuilds `table.md` from
`summary.yaml`).
