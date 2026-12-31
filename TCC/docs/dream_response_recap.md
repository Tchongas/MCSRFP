# Critique of Dream Investigation Results (Photoexcitation, 2020) — Math Summary & 6-Year Retrospective

A technical breakdown of the mathematics in Dream's commissioned rebuttal (`Dream_response.pdf`, authored by anonymous astrophysicist "Photoexcitation", December 21, 2020), along with the major mathematical errors, coding bugs, and critiques 6 years later.

---

## 1. Core Thesis & Headline Numbers

Photoexcitation's paper was commissioned by Dream to review the Minecraft Speedrunning Team (MST) report (`dream.pdf`). Rather than claiming Dream was definitely innocent, it argued that the MST's **1 in 7.5 trillion** figure was **too extreme** by several orders of magnitude:

| Hypothesis / Scenario | Pearls | Blaze Rods | Combined (before bias) | After Bias Corrections |
| :--- | :---: | :---: | :---: | :---: |
| **6 "Lucky" Streams Only** | $10^{-10}$ | $3 \times 10^{-8}$ | $1.2 \times 10^{-16}$ | **$10^{-8}$ ($\approx 1$ in $100$ million)** |
| **6 Streams (allowing any streak length $N \approx 10$)** | — | — | — | **$10^{-7}$ ($\approx 1$ in $10$ million)** |
| **All 11 Streams Combined** | $3 \times 10^{-4}$ | $10^{-6}$ | $7 \times 10^{-9}$ | **$0.7$ ($\approx 1$ in $2$, "consistent with chance")** |

*(Even in Photoexcitation's own best-case 6-stream calculation, the odds were still **1 in 100 million** to **1 in 10 million**.)*

---

## 2. Summary of the Math in the Response Paper

### 2.1 "Barter Stopping" & Bayesian Modeling (Section 6)
- **The Claim:** Speedrunners stop bartering as soon as they hit $10\text{–}12$ ender pearls, meaning the *last* barter in a session is always a success. Therefore, Photoexcitation argued the Binomial distribution is invalid and replaced it with a Monte Carlo **"Barter Stopping"** simulation (essentially a negative binomial / stopping-time model).
- **Bayesian Boost Parameter:** Instead of a frequentist $p$-value, he defined a "probability boost" factor $b \in [1, 5]$ (with a flat/uniform prior on a 41-point grid from $b = 1.0$ to $b = 5.0$, where $b = 1$ is vanilla $\frac{20}{423}$) and computed the relative posterior probability at $b = 1$:
  - **Pearls (Binomial only):** $5 \times 10^{-12}$ (matches MST's naive $5.65 \times 10^{-12}$).
  - **Pearls (Barter Stopping):** $3 \times 10^{-10}$ — a **factor of ~100 increase** over the binomial model.
  - **Optional Stopping (Section 6.3):** Instead of MST's Pascal-triangle DP, he simply **dropped the final run** (3 gold for 2 pearl trades), which raised the pearl probability to $3 \times 10^{-9}$. He then "split the difference" and used **$10^{-10}$**.
  - **Blaze Rods (Section 6.4):** Found that stopping at 7 blaze rods barely changed the distribution, so he used the binomial Bayesian model over $p \in [0.5, 0.9]$, getting **$3 \times 10^{-8}$** (peaking around $\hat{p} \approx 0.70$).

### 2.2 Combining Probabilities (Section 7.2)
To combine $n$ independent uniform $p$-values whose product is $z$, he used the exact distribution of the product of $n$ $\text{Uniform}(0,1)$ variables:

$$P\left(\prod_{i=1}^{n} U_i \le z\right) = \int_0^z \frac{(-\ln x)^{n-1}}{(n-1)!}\,dx$$

For $n = 2$, this simplifies to:

$$p_{\text{combined}} = z(1 - \ln z)$$

*(Note: Photoexcitation remarked that this "seemed similar" to MST's Fisher's Method. In fact, it is **mathematically identical** to Fisher's Method for $n=2$, since $-2\ln z \sim \chi^2_4$ has survival function $z(1 - \ln z)$!)*

Plugging in $z = 10^{-10} \times 3 \times 10^{-8} = 3 \times 10^{-18}$ yields:

$$p_{\text{combined}} = (3 \times 10^{-18})\big(1 - \ln(3 \times 10^{-18})\big) \approx \mathbf{1.2 \times 10^{-16}}$$

### 2.3 Bias Corrections — The $10^8$ Multiplier (Section 8)
Photoexcitation replaced MST's stream, runner, and p-hacking corrections with a single massive multiplier of **$10^8$**:
1. **Livestream Volume ($\times 10^5$):** Estimated $\sim 30$ new top-1000 records/day $\times 10 \approx 300$ livestream runs/day $\implies \mathbf{10^5}$ livestream runs per year.
2. **P-Hacking ($\times 1{,}000$):** Dream provided a Google Doc listing **37 random events** in Minecraft speedruns. Choosing any 2 gives $37 \times 36 \approx \mathbf{1{,}000}$ (vs. MST's $10 \times 9 = 90$).
3. **Combined Multiplier:** $10^5 \times 1{,}000 = \mathbf{10^8}$.
   - For the 6 streams: $1.2 \times 10^{-16} \times 10^8 \approx \mathbf{10^{-8}}$ (**1 in 100 million**).
   - Allowing any streak length up to $N \approx 10$: $\mathbf{10^{-7}}$ (**1 in 10 million**).

### 2.4 Including All 11 Streams (Section 7.3)
Dream provided data for the **5 earlier streams** ($12/356$ pearl trades, $73/134$ blaze rods — completely normal).
- Combining all 11 streams ($54/618$ pearls, $284/439$ rods) gave Bayesian probabilities of $3 \times 10^{-4}$ (pearls) and $10^{-6}$ (rods), combining to $7 \times 10^{-9}$.
- Multiplying by $10^8$ produced **$0.7$ ($\approx 1$ in $2$)**, which Photoexcitation argued is "completely consistent with chance" unless you have an independent reason to split the data at stream 6.

---

## 3. Major Mathematical Errors & Critiques (6 Years Later)

This paper became famous in the statistics community for having several **glaring mathematical errors**—especially in its code (Appendix A)—that artificially inflated Dream's odds:

### 3.1 The "Barter Stopping" Fallacy (Factor of 100 Error)
Photoexcitation's biggest claim was that "Barter Stopping" makes Dream's pearl odds **100× more likely**. **This violates the Likelihood Principle.**
- Under *both* a Binomial model and a Negative Binomial (barter stopping) model, the probability of observing $k$ successes and $n-k$ failures is:
  $$P_{\text{Binom}} = \binom{n}{k} p^k (1-p)^{n-k} \qquad \text{vs.} \qquad P_{\text{NegBin}} = \binom{n-1}{k-1} p^k (1-p)^{n-k}$$
- Notice that the $p$-dependent part $p^k (1-p)^{n-k}$ is **identical**! In a Bayesian posterior over $p$ (or boost factor $b$), the combinatorial prefactors $\binom{n}{k}$ and $\binom{n-1}{k-1}$ **cancel out completely**. Barter stopping should have changed the Bayesian posterior by a factor of **$1$**, not **$100$**.
- *Why did his code get a factor of 100?* In Appendix A (pp. 17–18), his Monte Carlo simulation threw away the actual number of pearl trades (`dream_successes`) and only matched on total gold spent (`current_gold`), mixing 2-trade and 3-trade outcomes—and he even had a bug where he simulated `num_pearls_needed = 10` but checked `if dream_goalof12[this_trade] == 1:` in the loop!

### 3.2 Grid-Size Bug in the Bayesian Posterior (Appendix A, p. 19)
In his Python code, Photoexcitation evaluated the likelihood on a **41-point discrete grid** (`linspace(1, 5, 41)`) and reported:
```python
print(total_prob / numpy.sum(total_prob))
```
He then read off the first element (`boost = 1.0`) as "the probability that there was no boost."
- **The Error:** That number is a **discrete grid slice of a continuous probability density**, not a probability mass! If he had used 410 grid points instead of 41, his reported probability of `boost = 1` would have dropped by **10×**; with 4,100 points, by **100×**. You cannot get the probability of a point null hypothesis ($b = 1$) from a continuous uniform prior without assigning a discrete prior probability mass to $b = 1$.

### 3.3 The Coin-Flip Union Bound Error (Section 7.1)
To attack MST's stream-selection bound, Photoexcitation claimed that for getting **20 heads in a row in 100 coin flips**, MST's Bonferroni bound ($80 / 2^{20} \approx 1\text{ in }13{,}000$) was *smaller* than the true probability, which he claimed was **1 in 6,300**.
- **The Error:** It is mathematically impossible for a union bound to be smaller than the true probability. The exact probability of a run of $\ge 20$ heads in 100 flips is actually $\approx 3.86 \times 10^{-5}$ (**1 in 25,900**), which *is* strictly less than $1\text{ in }13{,}000$. Photoexcitation miscalculated the coin-flip example by a factor of ~4.

### 3.4 The "37 Random Events" P-Hacking Inflation ($\times 1{,}000$)
If MST's $\times 90$ p-hacking penalty was already overly generous, Photoexcitation's **$37 \times 36 \approx 1{,}000$** (based on a list of 37 random mechanics Dream compiled) was absurd from a speedrunning perspective—treating obscure, minor RNG events as equally likely to be modded or investigated as the two core bottlenecks of 1.16 RSG (pearls and blaze rods).

### 3.5 Overcounting Streams & Diluting with the 5 Earlier Streams
- **Stream Volume ($\times 10^5$):** Multiplying by $10^5$ individual *runs* per year treats every single run as an independent 6-stream window (~50 runs each), heavily overcounting the number of comparable 6-stream blocks.
- **The 11-Stream Dilution:** Mixing 5 normal streams with 6 cheated streams to claim "overall it looks fine" is a classic dilution fallacy. Even if someone flips a fair coin 500 times and then switches to a double-headed coin for 50 flips, averaging all 550 flips together hides the change point—especially when Dream's 5-stream vs. 6-stream split coincided with his actual return to streaming (and, as he later admitted, when the mod was active).
