# 📐 PatientTriage.ai — Technical & Mathematical Architecture
**Accenture Innovation Challenge 2026 | Problem Track 2: PatientTriage.ai**

This document details the mathematical models, algorithmic mechanisms, and safety design choices implemented in `PatientTriage.ai`.

---

## 1. Physiological Vital Sign Acuity Formulation

### 1.1 Four-Point Normalization Curve
For a given physiological age band $b \in \text{AgeBand}$ and vital sign channel $k$, the reference parameters are defined as:
$$(n_{\text{low}}, n_{\text{high}}, c_{\text{low}}, c_{\text{high}})$$
Where $[n_{\text{low}}, n_{\text{high}}]$ is the normal range, and $c_{\text{low}}, c_{\text{high}}$ represent critical decompensation thresholds.

The single-channel severity $s_k(v)$ for observed value $v$ is computed via piece-wise linear saturation:
$$
s_k(v) = \begin{cases}
0.0 & \text{if } n_{\text{low}} \le v \le n_{\text{high}} \\
\min\left(1.0, \frac{n_{\text{low}} - v}{n_{\text{low}} - c_{\text{low}}}\right) & \text{if } v < n_{\text{low}} \\
\min\left(1.0, \frac{v - n_{\text{high}}}{c_{\text{high}} - n_{\text{high}}}\right) & \text{if } v > n_{\text{high}}
\end{cases}
$$

### 1.2 Dominant-Channel Aggregation (Eliminating the Dilution Bug)
Standard mean deviation approaches dilute critical single-channel abnormalities (e.g. $SpO_2 = 82\%$) when averaged with four normal vitals.

`PatientTriage.ai` implements a **dominant-channel floor with damped noisy-OR remainder**:
1. Compute age-weighted severities: $\tilde{s}_k = \min(1.0, w_k^{(b)} \cdot s_k)$
2. Identify the dominant acute channel: $\text{top} = \max_k \tilde{s}_k$
3. Compute the multi-system residual interaction with damping factor $\gamma = 0.33$:
$$
\text{remainder} = 1 - \prod_{j \ne \text{argmax}(\tilde{s})} \left(1 - \min(0.99, \gamma \cdot \tilde{s}_j)\right)
$$
4. Aggregate physiological acuity:
$$
\text{Acuity} = 1 - (1 - \text{top}) \cdot (1 - \text{remainder})
$$
**Guarantee:** $\text{Acuity} \ge \text{top}$. A single saturated critical vital ($s_k = 1.0$) guarantees $\text{Acuity} = 1.00$, irrespective of other readings.

---

## 2. Asymmetric Bayes Risk Decision Rule

In emergency triage, **under-triage** (classifying a critical patient as non-urgent) carries catastrophic clinical liability compared to **over-triage** (allocating resources early).

### 2.1 Asymmetric Cost Matrix $C(t, p)$
For true acuity level $t \in \{1, 2, 3, 4, 5\}$ and predicted level $p \in \{1, 2, 3, 4, 5\}$:
$$
C(t, p) = \begin{cases}
0 & \text{if } p = t \\
w_{\text{under}} \cdot (p - t)^{1.25} \cdot \left(1.0 + 0.25 \cdot (4 - (t-1))\right) & \text{if } p > t \text{ (Under-triage)} \\
w_{\text{over}} \cdot |p - t| & \text{if } p < t \text{ (Over-triage)}
\end{cases}
$$
Where $w_{\text{under}} = 2.0$ and $w_{\text{over}} = 1.0$.

### 2.2 Optimal Bayes Decision
Given the calibrated class posterior probability vector $\hat{P} = [P(y=1|x), \dots, P(y=5|x)]$:
$$
p^* = \arg\min_{p \in \{1,\dots,5\}} \sum_{t=1}^5 \hat{P}(y=t|x) \cdot C(t, p)
$$

---

## 3. Conformal Prediction & Uncertainty Representation

To satisfy regulatory expectations (SaMD & HIPAA), the model outputs **Adaptive Prediction Sets (APS)** with statistical coverage guarantees under finite sample bounds.

### 3.1 Non-Conformity Score
For calibration instance $(x_i, y_i)$, sort class probabilities in descending order:
$$P_{(1)}(x_i) \ge P_{(2)}(x_i) \ge \dots \ge P_{(5)}(x_i)$$
The conformity score $\alpha_i$ represents the cumulative mass required to encompass the true label $y_i$:
$$
E_i = \sum_{j=1}^{\text{rank}(y_i)} P_{(j)}(x_i)
$$

### 3.2 Finite-Sample Quantile & Acuity Closure
For target significance level $\alpha = 0.07$ (target coverage $1 - \alpha \ge 93\%$):
$$\hat{q}_k = \text{Quantile}\left(\{E_i : y_i = k\}, \frac{\lceil(n_k + 1)(1 - \alpha)\rceil}{n_k}\right)$$

For inference on a new arrival $x_{n+1}$, include ESI level $k$ if:
$$\sum_{j=1}^{\text{rank}(k)} P_{(j)}(x_{n+1}) \le \hat{q}_k$$

**Acuity Closure:** If ESI level $k$ is included in the plausible set, all higher acuity levels $\{1, \dots, k-1\}$ are included:
$$\mathcal{C}(x) = [\min(\mathcal{C}_{\text{raw}}), \max(\mathcal{C}_{\text{raw}})]$$
This enables clinicians to see immediate safety bounds: *"Cannot rule out ESI-2"*.

---

## 4. Bounded Queue Priority & SLA Deterioration Loop

The waiting room queue is managed as a min-heap ordered by the tuple:
$$\text{Priority Key} = \left(\text{ESI Level}, \text{Arrival Timestamp}\right)$$

### 4.1 Safe Wait SLA Thresholds
- **ESI 1:** $0\text{ min}$ (Immediate resuscitation)
- **ESI 2:** $10\text{ min}$
- **ESI 3:** $30\text{ min}$
- **ESI 4:** $60\text{ min}$
- **ESI 5:** $120\text{ min}$

### 4.2 Bounded Escalation Invariant
If $\Delta t_{\text{wait}} > T_{\text{limit}}(\text{ESI})$:
- The patient priority is escalated by **at most 1 step**: $\text{ESI}_{\text{new}} = \max(\text{ESI} - 1, 2)$.
- Hard floor of ESI-2 prevents long waits from drowning the resuscitation bay (ESI-1).
- Repeat breaches activate persistent visual alert badges rather than compounding cascade loops.

---

## 5. Cryptographic SHA-256 Audit Hash Chain

Every event (triage assessment, data quality drop, queue movement, and clinician override) is appended to an immutable hash chain:

$$
H_n = \text{SHA-256}\left(\text{Seq}_n \,\|\, \text{Timestamp}_n \,\|\, \text{Event}_n \,\|\, \text{Actor}_n \,\|\, H_{n-1} \,\|\, \text{Payload}_n\right)
$$
With genesis anchor $H_0 = \text{GENESIS\_BLOCK\_00000000000000000000000000000000}$.

Any retrospective alteration of historic triage rows or overrides invalidates the hash verification:
$$\text{verify}() \to (False, \text{tampered\_index})$$
Ensuring strict regulatory compliance with **US-HIPAA 45 CFR §164.312(b)** and **EU-GDPR Article 22**.
