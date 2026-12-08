# Test case 3: autocall observed at discrete dates — implementation

This note documents the implementation of the work plan `rapports/cas_test_3_autocall_plan.pdf`
(7 December 2026). Code: `learning_option_pricing/pricing/autocall.py`,
`learning_option_pricing/pricing/autocall_reference.py`,
`experiments/python_scripts/exp_autocall/autocall_discrete_dates.py`; tests:
`test/pricing/test_autocall.py`.

## 1. Contract and cascade

Let $0=t_0<t_1<\dots<t_N=T$ be the observation dates, $A>0$ the recall level,
$c_1,\dots,c_N>0$ the coupons and $P\in(0,A)$ the protection level. The default contract is
$N=3$, $t_i=i/3$, $c_i=0.05\,i$, $A=1$, $P=0.6$, $r=0.03$, $\sigma=0.3$, $S_0=1$.

For $i=1,\dots,N$ let $Q_i=\Omega\times(t_{i-1},t_i)$ and $\tau=t_i-t$. The price
$V:\Omega\times[0,T]\to\mathbb R$ solves $\mathcal L^{BS}V=0$ on $Q_i$ with $V(\cdot,t_i)=g_i$,
where

$$
g_N(s)=\min(s,P)+c_N\mathbf 1_{s\ge A}+(1-P)\mathbf 1_{s\ge P},\qquad
g_i(s)=(1+c_i)\mathbf 1_{s\ge A}+V(s,t_i^+)\mathbf 1_{s<A}\quad(i<N).
$$

The intervals are trained sequentially, from $Q_N$ to $Q_1$. On $Q_i$, $i<N$, the continuation
value $V(\cdot,t_i^+)$ is replaced by $F_i(s)=\Phi_{i+1}(s,t_i)$, the start slice of the trained
network of the next interval. $F_i$ is tabulated once, on 4001 uniform nodes of
$[s_{\min},s_{\max}]$, and evaluated by a cubic spline (not-a-knot). The table interpolates
$\Phi_{i+1}(\cdot,t_i)$ exactly at the nodes. The cost of an iteration therefore does not depend
on the number of intervals that follow.

## 2. Truncation and far-field data

The price range is truncated to $[s_{\min},s_{\max}]=[0.1,2.5]$, with the lateral data

$$
\psi(s_{\min},t)=s_{\min},\qquad \psi(s_{\max},t)=(1+c_i)\,e^{-r(t_i-t)}\quad\text{on }Q_i .
$$

Without lateral data, the truncated problem has no unique solution. Against the reference of
Section 7, $\max_t|V-\psi|$ on the two faces is at most $1.1\times10^{-8}$ on each interval
(measured on 201 values of $\tau$ per interval; recorded in every run as `far_field_datum_error`). The two data agree with $g_i$ at the corners
$(s_{\min},t_i)$ and $(s_{\max},t_i)$.

## 3. Trial solution

On $Q_i$, with $d_i(s,t)=\tau(s-s_{\min})(s_{\max}-s)/(s_{\max}-s_{\min})$,

$$
\Phi_i=U_i+E_i+h_i+\ell_i+d_i\,\Psi_i .
$$

- **Jumps.** For $i<N$, one jump at $A$ of size $\Delta_i=1+c_i-F_i(A)$. At maturity, two jumps:
  $\Delta_A=c_N$ at $A$ and $\Delta_P=1-P$ at $P$.
- **Enrichment.** $E_i=\sum_J\chi_J\,\Delta_J\,\Lambda(\xi_J)$ with
  $\xi_J=\ln(s/J)/(\sigma\sqrt{2\tau})$ and $\Lambda(\xi)=\tfrac12(1+\operatorname{erf}\xi)$
  (Proposition 3 of the plan), or the learned profile of Section 4.
- **Cutoff.** $\chi_J(s,t)=\eta(|s-J|)\,\eta(\tau)$ with
  $\eta(r)=1-\zeta\big((r-\delta_0)/(\delta_1-\delta_0)\big)$ and $\zeta$ the $C^\infty$ smooth
  step; $\delta_0=0.05$, $\delta_1=0.15$.
- **Exact part.** $U_N=s-C(s;P,\tau)$ (the Black–Scholes price of the payoff $\min(s,P)$) and
  $U_i=-\kappa_i\,C(s;A,\tau)$ for $i<N$, with $C$ the Black–Scholes call and
  $\kappa_i=F_i'(A)$, the derivative of the spline table of the trained network $\Phi_{i+1}(\cdot,t_i)$. It is an
  approximation of $\partial_sV(A,t_i^+)$, not that quantity: the two are recorded in every run (`datum` in
  `interval_summary.yaml`). Since $\mathcal L^{BS}U_i=0$, $U_i$ is excluded from the residual computed
  by automatic differentiation.
- **Frozen part.** $h_N(s)=\sum_J(1-\eta(|s-J|))\,\Delta_J\mathbf 1_{s\ge J}$ and, for $i<N$,
  $h_i(s)=\bar F_i(s)+(1-\eta(|s-A|))\,\Delta_i\mathbf 1_{s\ge A}$, where $\bar F_i=F_i$ on $s<A$
  and $\bar F_i(s)=F_i(A)+\kappa_i(s-A)$ on $s\ge A$.
- **Lateral lift.** $\ell_i$ is affine in $s$ and sets the traces on $s=s_{\min}$ and
  $s=s_{\max}$ equal to $\psi$.

**Traces (proven, checked to $10^{-12}$ in float64 for random networks).** At $t=t_i$,
$\chi_J=\eta(|s-J|)$ and $\Lambda(\xi_J)=\mathbf 1_{s\ge J}$, so
$E_i+h_i=\sum_J\Delta_J\mathbf 1_{s\ge J}+\big(g_i-\sum_J\Delta_J\mathbf 1_{s\ge J}\big)-U_i(\cdot,t_i)$,
hence $\Phi_i(\cdot,t_i)=g_i$; on the lateral faces $d_i=0$ and $\Phi_i=\psi$.

**Smoothness for $t<t_i$.** $U_i$ is $C^\infty$ for $\tau>0$; $h_i$ is $C^1$ (its second
derivative jumps at $A$ for $i<N$); $\chi_J$ is $C^\infty$ because $\eta$ is constant near $0$.
The trial solution therefore has neither a jump nor a first-derivative discontinuity at $A$ or $P$
for $t<t_i$ (tested).

### Differences from the plan

1. Proposition 5 of the plan takes $h_i(s,t)=H_i(s)$ frozen in time. $H_i$ has a
   first-derivative discontinuity at $A$ ($i<N$) or at $P$ ($i=N$), which would then be present
   on the whole segment $\{s=\text{const}\}\times(t_{i-1},t_i)$, where $\mathcal L^{BS}h_i$ is a
   measure. This discontinuity is assigned to the exact solution $U_i$.
2. The cutoff of the plan uses the $\ell^1$ distance $|s-J|+\tau$. Since the jump is inside the
   face, the segment $s=J$ with $\tau\in(\delta_0,\delta_1)$ belongs to the transition region,
   where $|s-J|+\tau$ is not differentiable in $s$. The tensor-product cutoff
   $\eta(|s-J|)\eta(\tau)$ is $C^\infty$.
3. The truncation requires the lateral data of Section 2.

## 4. Learned profile

$\Lambda_{\theta'}(\xi)=\tfrac12(1+\tanh\xi)+\operatorname{sech}(\xi)\,g_{\theta'}(\xi)$, with
$g_{\theta'}$ a fully connected $\tanh$ network (width 32, depth 2, output layer initialised to
zero), one per interval, shared by the jumps of the interval and trained jointly with $\Psi_i$.
For every $\theta'$, $\Lambda_{\theta'}\to0$ as $\xi\to-\infty$ and $\Lambda_{\theta'}\to1$ as
$\xi\to+\infty$, so the traces of Section 3 hold. $\operatorname{sech}\xi$ is evaluated as
$2e^{-|\xi|}/(1+e^{-2|\xi|})$. The reported distance is
$\max_{|\xi|\le10}|\Lambda_{\theta'}(\xi)-\tfrac12(1+\operatorname{erf}\xi)|$.

## 5. Penalty baseline

$\Phi_i=\Psi_i$. Loss:
$\overline{w(\mathcal L^{BS}\Phi_i)^2}+\lambda_T\,\overline{w(\Phi_i(s,t_i)-g_i)^2}
+\lambda_\ell\big(\overline{(\Phi_i(s_{\min},t)-\psi)^2}+\overline{(\Phi_i(s_{\max},t)-\psi)^2}\big)$,
with $\lambda_T=\lambda_\ell=1$. Terminal points: a uniform group and, for each jump, $|s-J|$
log-uniform on $[10^{-6},0.1]$ with a random sign, with importance weights $w=u/m$.

## 6. Collocation and training

Per batch, 4096 points: a uniform group on
$[s_{\min},s_{\max}]\times\{10^{-6}\le\tau\le t_i-t_{i-1}\}$ and, for each jump, a fraction $0.25$
uniform on the two-sided triangle $\{|s-J|+\tau\le0.1,\ \tau\ge10^{-6}\}$, with importance weights
$w=u/m$. Adam with learning rate $0.01$, decay $0.85$ every 2000 iterations up to 10000 and every
5000 afterwards; 50000 iterations per interval; restored state of minimum loss on a fixed
validation set of 65536 points. Float32, 4 threads.

## 7. Reference

- $Q_N$: $V=s-C(s;P,\tau)+c_N\,D(s;A,\tau)+(1-P)\,D(s;P,\tau)$, with $D$ the cash-or-nothing
  digital.
- $Q_i$, $i<N$: with $m=\ln s+(r-\sigma^2/2)\tau$ and $z_A=(\ln A-m)/(\sigma\sqrt\tau)$,
  $V=(1+c_i)\,D(s;A,\tau)+e^{-r\tau}\int_{-12}^{\min(z_A,12)}F^{\mathrm{ex}}_{i+1}(e^{m+\sigma\sqrt\tau z})\,\varphi(z)\,dz$,
  computed by Gauss–Legendre quadrature (256 nodes). $F^{\mathrm{ex}}_{i+1}$ is the closed form
  on $Q_N$, or a cubic spline in $\ln s$ of the previous level (6001 nodes).
- Greeks, with $x=\ln s$: $\partial_sV=V_x/s$, $\partial_{ss}V=(V_{xx}-V_x)/s^2$. On $Q_N$ in closed form. On
  $Q_i$, $i<N$, the integral written in the absolute log-price $y$ depends on $x$ only through the Gaussian kernel;
  with $y=m+\sigma\sqrt\tau z$, $\partial_x$ multiplies the integrand by $z/(\sigma\sqrt\tau)$ and $\partial_{xx}$
  by $(z^2-1)/(\sigma^2\tau)$, so no derivative of the continuation value enters.
- Checks: halving the quadrature nodes and the table points changes the price by at most
  $10^{-10}$ (test); the reference agrees with Monte Carlo at $(S_0,0)$ within 4 standard errors
  (test, $10^6$ paths). Each run logs the Monte-Carlo check with $2\times10^6$ paths.

### Independent validation by Crank–Nicolson with Rannacher start-up

`learning_option_pricing/solvers/autocall_crank_nicolson.py` solves the same cascade on a uniform grid in
$x=\ln s$, $\Delta x=|\ln P|/M$ (so that $\ln P$ and $\ln A$ are nodes), $x\in[-5,3]$ with the lateral data of
Section 2, $K=2M$ time steps per interval, the first two replaced by four implicit Euler half-steps after each
date (Rannacher start-up), and the datum at a jump node equal to the mean of its one-sided limits. The datum of
$Q_i$ is built from its own solution on $Q_{i+1}$: only the contract is shared with the reference. Greeks by
central differences.

Measured (`experiments/python_scripts/exp_autocall/validate_reference_crank_nicolson.py`, run
`data/validate_reference_crank_nicolson/20261208_221151_grids64-128-256-512-1024/`), on the grid nodes of
$[0.3,1.7]$, at $\tau\in\{L/64,L/16,L/4,L\}$, $L=1/3$, $M\in\{64,\dots,1024\}$:

- the ratio of the maximal differences between consecutive grids lies in $[3.98,4.14]$ for $\tau\ge L/16$ (price,
  Delta, Gamma, three intervals), i.e. second-order convergence of the Crank–Nicolson solution to the reference;
- at $\tau\in\{L/4,L\}$, the Richardson extrapolation $(4q_{1024}-q_{512})/3$ differs from the reference by at most
  $3.1\times10^{-11}$ (price), $5.1\times10^{-10}$ (Delta) and $3.6\times10^{-8}$ (Gamma);
- at $\tau=L/64=5.2\times10^{-3}$, the Crank–Nicolson solution is not yet in its asymptotic regime near the
  jumps (ratios up to 6.4 between $M=64$ and $M=128$), and the extrapolated Gamma differs by up to $0.28$ on $Q_3$.

The levels $\tau<L/64$ of the evaluation (down to $10^{-6}$) are not covered by this comparison; there the
reference is checked only by its limit at $\tau\to0$ and by finite differences of its own price.

## 8. Evaluation

For each interval: levels $\tau_k=10^{-6+k/2}<t_i-t_{i-1}$ and $\tau=t_i-t_{i-1}$; prices: 401
uniform points of $[0.3,1.7]$ and 50 points per side of each jump, uniform in the similarity
variable. Quantities: price, $\partial_s$ and $\partial_{ss}$ (automatic differentiation of the whole trial
solution, training dtype) against those of the reference. Regions: jump windows $|s-J|+\tau\le0.1$, their
complement, and the price slices $[0.3,P-0.1)$, $[P-0.1,P+0.1)$, $[P+0.1,A-0.1)$, $[A-0.1,A+0.1)$, $[A+0.1,1.7]$
(`price_slices`; the same slices on every interval). `--aggregate` reports, per mode, interval, quantity and
slice, the median, minimum and maximum over the seeds of the maximal absolute error at $t=t_{i-1}$ and over all
levels, and the price error at $(S_0,0)$; it reports no loss value. Also recorded: the error
of the datum $F_i$ against the exact continuation value on $s<A$, the learned and exact
$\Delta_i$ and $\kappa_i$, the violations of the constraints, and the price at $(S_0,0)$.
