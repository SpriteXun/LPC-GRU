# Reference DP–damage equations

These equations define the analytical law used by [generate.py](../generate.py). See [dataset.md](dataset.md) for the material parameters and units.

## Stress and yield surface

Let $\mathbf C$ be the isotropic elastic stiffness determined by $E$ and $\nu$. Compression is positive. Effective and nominal stresses are

$$
\boldsymbol{\sigma}_{\mathrm{eff}}=\mathbf C:(\boldsymbol{\varepsilon}-\boldsymbol{\varepsilon}_p),
\qquad \boldsymbol{\sigma}=(1-D)\boldsymbol{\sigma}_{\mathrm{eff}}.
$$

With $p=\mathrm{tr}(\boldsymbol{\sigma}_{\mathrm{eff}})/3$, $\mathbf s=\boldsymbol{\sigma}_{\mathrm{eff}}-p\mathbf I$ and $q=\sqrt{3\mathbf s:\mathbf s/2}$, the yield condition is

$$
f=q-\alpha(\kappa)p-k(\kappa)\leq 0.
$$

## Strength evolution

The plastic internal time $\kappa$ controls both mobilization and softening.

$$
m(\kappa)=\left[m_0+(1-m_0)\frac{\kappa}{\kappa+\kappa_m}\right]
\left[1+\left(\frac{\kappa}{\kappa_s}\right)^{n_s}\right]^{-1}.
$$

$$
\phi=\phi_r+(\phi_p-\phi_r)m,\qquad
c=c_r+(c_p-c_r)m.
$$

$$
\alpha=\frac{6\sin\phi}{3-\sin\phi},\qquad
k=\frac{6c\cos\phi}{3-\sin\phi}.
$$

Angles in the parameter file are in degrees and are converted to radians for trigonometric functions. The subscripts $p$ and $r$ denote fully mobilized and residual reference parameters. The actual peak depends on the evolution of $m$ and the loading history.

## Non-associated flow and return mapping

For the trial mean effective stress $p_t$ and the input plastic internal time $\kappa_n$, hold the following coefficient fixed during the local solve.

$$
\beta=\beta_0\tanh\left(\frac{p_d-p_t}{p_w}\right)
\exp(-\kappa_n/\kappa_\beta).
$$

For a plastic step, solve for $\lambda\geq0$ using the bulk modulus $K$ and shear modulus $\mu$.

$$
\max(q_t-3\mu\lambda,0)
-\alpha(\kappa_n+\lambda)(p_t+K\beta\lambda)
-k(\kappa_n+\lambda)=0.
$$

$$
\Delta\boldsymbol{\varepsilon}_p=
\min\left(\lambda,\frac{q_t}{3\mu}\right)\frac{3\mathbf s_t}{2q_t}
-\frac{\lambda\beta}{3}\mathbf I,\qquad
\kappa_{n+1}=\kappa_n+\lambda.
$$

Take the deviatoric direction as zero for vanishing trial deviatoric stress. At the cone apex, only the deviatoric correction is capped. The implementation converts tensorial plastic shear increments to engineering shear.

## Damage

Use $p_+=\max(p,0)$ at the returned effective stress. The superscript 0 denotes the zero-pressure scale.

$$
\kappa_{D0}=\kappa_{D0}^{0}+a_Dp_+,\qquad
\kappa_{D1}=\kappa_{D1}^{0}(1+b_Dp_+),\qquad
D_{\max}=D_{\max,0}\exp(-p_+/p_D).
$$

$$
D_{n+1}=\max\left(D_n,\min\left(0.98,
D_{\max}\left[1-\exp\left(-\frac{\max(\kappa_{n+1}-\kappa_{D0},0)}{\kappa_{D1}}\right)\right]\right)\right).
$$

Damage evolves only on successful plastic steps. The fields `kappa_D0`, `kappa_D1`, `kappa_D0_p`, `kappa_D1_p`, `p_Dmax` and `n_soft` correspond to $\kappa_{D0}^{0}$, $\kappa_{D1}^{0}$, $a_D$, $b_D$, $p_D$ and $n_s$, respectively.
