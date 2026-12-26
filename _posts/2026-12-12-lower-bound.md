---
title: "How Much Information Is in a Ranking?"
date: 2026-12-12
permalink: /posts/2026/12/pbrl-lower-bound/
description: "A Tightened Lower Bound for Preference-Based Reinforcement Learning."
categories:
  - blog
tags:
  - lower-bounds
---

## TL;DR

We improve the lower bound of preference-based reinforcement learning (PbRL) from Lee *et al.* (2025) and establish minimax optimality when the ranking size $K$ stays constant. You can find the full proof [here](/files/lower_bound_notes.pdf).

## Introduction

In their NeurIPS 2025 paper, "Preference-based Reinforcement Learning beyond Pairwise Comparisons: Benefits of Multiple Options", Lee *et al*. study how ranking feedback improves the sample efficiency of PbRL.

When each query consists of $K$ options, they establish a leading-order suboptimality upper bound of

$$
\widetilde{\mathcal O}\left(\frac{d}{\sqrt{KT}}\right),
$$

where $d$ is the feature dimension and $T$ is the number of queries. However, their lower bound is

$$
\Omega\left(\frac{d}{K\sqrt T}\right),
$$

leaving a gap of $\sqrt K$.

In this note, we show that this gap can be closed by deriving a sharper bound on the KL divergence between two Plackett–Luce (PL) ranking distributions. The resulting lower bound is

$$
\operatorname{SubOpt}(T)
=\Omega\left(\frac{d}{\sqrt{KT}}\right).
$$

This matches the leading upper-bound term up to logarithmic factors.

## A sharper KL divergence bound

Consider a set of actions $S$, where each action $a$ is associated with a feature vector $\phi_a\in\mathbb R^d$. Under the Plackett-Luce (PL) model, the probability of observing a ranking $\sigma$ is

$$
P_\theta(\sigma\mid S)
=
\prod_{j=1}^{|S|}
\frac{\exp(\phi_{\sigma_j}^\top\theta)}
{\sum_{k=j}^{|S|}
\exp(\phi_{\sigma_k}^\top\theta)}.
$$

The lower-bound argument of Lee et al. relies on the following inequality (Lemma F.2):

$$
D_{\mathrm{KL}}(P_\theta\|P_{\theta'})
\leq
\frac K2
\sum_{a\in S}
\left(\phi_a^\top(\theta'-\theta)\right)^2,
$$

where $\lvert S\rvert\leq K$.

The additional factor of $K$ can be removed by exploiting the sequential structure of the PL model.

**Lemma.** For any $\theta,\theta^\prime\in\mathbb R^d$, define $u_a:=\phi_a^\top(\theta^\prime-\theta)$, $\bar u:=\frac1{\lvert S\rvert}\sum_{a\in S}u_a$, and $\omega:=\max_{a\in S}u_a-\min_{a\in S}u_a$. Then

$$
D_{\mathrm{KL}}(P_\theta\|P_{\theta'})
\leq
\frac{e^\omega}{2}
\sum_{a\in S}(u_a-\bar u)^2.
$$

Unlike the previous bound, this inequality has no explicit multiplicative dependence on the ranking size. It is also invariant to a common shift in the utility perturbations, reflecting the translation invariance of the PL model.

*Proof.* Let $\mathcal F_{j-1}$ denote the $\sigma$-algebra of the first $j-1$ selected items, and define

$$
g_j(s)=
\log\sum_{k=j}^{|S|}
\exp\left(
\phi_{\sigma_k}^\top\theta+su_{\sigma_k}
\right).
$$

Hereafter denote $\mathbb E_{\theta}[\cdot] := \mathbb E_{\sigma \sim \mathbb P_\theta(\cdot \mid S)}[\cdot]$. By the chain rule for KL divergence,

$$
D_{\mathrm{KL}}(P_\theta\|P_{\theta'})
=
\mathbb E_\theta
\left[
\sum_{j=1}^{|S|}
\big(g_j(1)-g_j(0)-g_j'(0)\big)
\right].
$$

Writing $\theta_s=\theta+s(\theta^\prime-\theta)$ and letting $p_{\theta_s}$ denote the categorical choice distribution over the remaining items, we have $g_j^{\prime\prime}(s)=\operatorname{Var}\_{a \sim p_{\theta_s}}(u_a)$. Since

$$
\frac{p_{\theta_s}(a)}{p_\theta(a)}
\leq e^\omega,
$$

for any constant $c\in\mathbb R$,

$$
\begin{aligned}
g_j''(s)
&\leq
\mathbb E_{a\sim p_{\theta_s}}[(u_a-c)^2] \\
&\leq
e^\omega
\mathbb E_\theta
\left[(u_{\sigma_j}-c)^2
\mid\mathcal F_{j-1}\right].
\end{aligned}
$$

Applying Taylor's theorem and the law of total expectation gives

$$
\begin{aligned}
D_{\mathrm{KL}}(P_\theta\|P_{\theta'})
&\leq
\frac{e^\omega}{2}
\mathbb E_\theta
\left[\sum_{j=1}^{|S|}
(u_{\sigma_j}-c)^2\right] \\
&=
\frac{e^\omega}{2}
\sum_{a\in S}(u_a-c)^2.
\end{aligned}
$$

Choosing $c=\bar u$ completes the proof. $\square$

The key observation is that although an item may appear in multiple remaining choice sets, it is selected exactly once in a complete ranking. Retaining the choice probabilities before summing over stages allows us to exploit this structure and avoid an unnecessary factor of $K$.

## An improved minimax lower bound

Following Lee *et al.*, consider a context-free instance with feature space $\Phi=\mathbb S^{d-1}$ and parameter space $\Theta=\lbrace -\mu,\mu\rbrace^d$ with $0<\mu\leq\min\lbrace d^{-1/2},1/4\rbrace$.

At each round $t$, the learner adaptively selects a set $S_t$ satisfying $2\leq \lvert S_t\rvert\leq K_t$, where $K_t$ is a deterministic cap, and observes a PL ranking.

Let $\theta^{(i)}$ denote the parameter obtained by flipping the $i$-th coordinate of $\theta$. Applying the preceding lemma with $\omega\leq4\mu\leq1$ yields

$$
D_{\mathrm{KL}}
\big(P_\theta(\cdot\mid S_t)
\,\|\,P_{\theta^{(i)}}(\cdot\mid S_t)\big)
\leq
2e\mu^2\sum_{a\in S_t}[\phi_a]_i^2.
$$

Following Lee *et al.*, we define

$$
U_{ti} :=
\sup_{\theta\in\Theta:\theta_i=\mu}
D_{\mathrm{KL}}
\big(P_\theta(\cdot\mid S_t)
\,\|\,P_{\theta^{(i)}}(\cdot\mid S_t)\big).
$$

Summing over coordinates, we obtain

$$
\sum_{i=1}^d U_{ti}
\leq
2e\mu^2\sum_{a\in S_t}\|\phi_a\|_2^2
=2e\mu^2|S_t|
\leq2e\mu^2K_t.
$$

This improves the corresponding bound in Lee et al. from $\mathcal O(\mu^2K^2)$ to $\mathcal O(\mu^2K)$ for constant ranking-size caps.

Let $n=\sum_{t=1}^T K_t$. Using the chain rule for KL divergence, an Assouad-type argument gives the following result.

**Theorem.** For any adaptive query rule $\pi$ and estimator $\widehat\theta$,

$$
\inf_{\widehat\theta,\pi}
\max_{\theta\in\Theta}
\mathbb E_\theta
\left[\|\widehat\theta-\theta\|_2^2\right]
\geq
\frac{d\mu^2}{2}
\left(1-\sqrt{\frac{2e\mu^2n}{d}}\right).
$$

In particular, if $n \ge \max\lbrace d^2/(8e), 2d/e\rbrace$, choosing $\mu=\sqrt{d/(8en)}$ gives

$$
\inf_{\widehat\theta,\pi}
\max_{\theta\in\Theta}
\mathbb E_\theta
\left[\|\widehat\theta-\theta\|_2^2\right]
\geq
\frac{d^2}{32en}.
$$

To translate this into a suboptimality lower bound, note that the optimal feature vector is $\theta/\Vert \theta\Vert_2$. Given a final policy $\widehat\pi_T$, construct the estimator

$$
\widehat\theta
:=
\sqrt d\,\mu\,
\mathbb E_{\phi\sim\widehat\pi_T}[\phi].
$$

Since $\Vert \theta\Vert_2=\sqrt d\,\mu$ and $\Vert \mathbb E_{\phi\sim\widehat\pi_T}[\phi]\Vert_2\leq1$, we have

$$
\|\theta-\widehat\theta\|_2^2
\leq
2\sqrt d\,\mu\,\operatorname{SubOpt}_\theta(T).
$$

Consequently,

$$
\boxed{
\inf_{\widehat\pi_T,\pi}
\max_{\theta\in\Theta}
\mathbb E_\theta[\operatorname{SubOpt}_\theta(T)]
\geq
\frac{d}{16\sqrt{2en}}.
}
$$

For $K_t=K$ at every round, this establishes the desired lower bound of $\Omega(d/\sqrt{KT})$.

## Implications

The improved lower bound closes the gap in the leading-order dependence on the ranking size.

| | Previous lower bound | Improved lower bound |
|---|---|---|
| Parameter estimation | $\Omega(d^2/(K^2T))$ | $\Omega(d^2/(KT))$ |
| Suboptimality | $\Omega(d/(K\sqrt T))$ | $\Omega(d/\sqrt{KT})$ |

When every query contains $K$ items, the improved lower bound matches the leading upper-bound term of Lee et al., establishing minimax optimality up to logarithmic factors in the regime where the non-leading terms are negligible.

More generally, for deterministic, potentially heterogeneous ranking sizes $\lvert S_t\rvert=K_t$, the lower bound and leading upper-bound term are, respectively,

$$
\Omega\left(\frac{d}{\sqrt{\sum_{t=1}^T K_t}}\right),
\qquad
\widetilde{\mathcal O}
\left(\frac dT\sqrt{\sum_{t=1}^T\frac1{K_t}}\right).
$$

By the Cauchy–Schwarz inequality,

$$
\frac{d}{\sqrt{\sum_{t=1}^T K_t}}
\leq
\frac dT\sqrt{\sum_{t=1}^T\frac1{K_t}},
$$

with equality if and only if all ranking sizes are equal.

Whether the upper bound can be improved to depend only on the total ranking budget when the ranking sizes are heterogeneous, is an open problem.

## References

Lee, J., Yi, S., and Oh, M.-h. (2025). Preference-based Reinforcement Learning beyond Pairwise Comparisons: Benefits of Multiple Options. Advances in Neural Information Processing Systems (NeurIPS).
