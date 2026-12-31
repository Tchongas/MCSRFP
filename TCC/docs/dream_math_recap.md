# Dream Investigation Results (2020) — Math Summary & 6-Year Retrospective

A technical breakdown of the mathematics in the Minecraft Speedrunning Moderation Team's December 2020 report (`dream.pdf`), along with critiques, implementation quirks, and how the analysis could be improved today.

---

## 1. The Raw Data & Naive Estimate

The investigation examined **6 consecutive Minecraft 1.16.1 RSG livestreams** by Dream in October 2020:

| Mechanic | Observed | Expected Rate ($p$) | Observed Rate ($\hat{p}$) | Naive Binomial $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Ender Pearl Barters** | $42 / 262$ | $\frac{20}{423} \approx 4.73\%$ | $16.03\%$ | $5.65 \times 10^{-12}$ ($\approx 1$ in $177$ billion) |
| **Blaze Rod Drops** | $211 / 305$ | $0.50 = 50\%$ | $69.18\%$ | $8.79 \times 10^{-12}$ ($\approx 1$ in $114$ billion) |

### Naive Binomial CDF
For $k$ or more successes in $n$ independent Bernoulli trials with success probability $p$:

$$P(X \ge k) = \sum_{i=k}^{n} \binom{n}{i} p^i (1 - p)^{n-i}$$

- **Pearls:** $P(X_{\text{pearls}} \ge 42) \approx 5.65 \times 10^{-12}$
- **Blaze Rods:** $P(X_{\text{rods}} \ge 211) \approx 8.79 \times 10^{-12}$
- **Naive Combined (assuming independence):**
  $$P(X_{\text{pearls}} \ge 42 \cap X_{\text{rods}} \ge 211) \approx 4.97 \times 10^{-23} \quad (\approx 1 \text{ in } 20 \text{ sextillion})$$

The paper explicitly notes that this naive number is **invalid** on its own because it ignores optional stopping, selection bias, and multiple testing.

---

## 2. The Four Bias Corrections ("Shifty Sam")

To construct a conservative **upper bound** on the true $p$-value (skewing the math in Dream's favor), the authors modeled a worst-case malicious investigator ("Shifty Sam") trying to frame Dream.

### 2.1 Optional Stopping (Section 8.1 & Appendix B)
- **The Problem:** A runner is more likely to end a stream or stop running 1.16 RSG after getting a Personal Best, which correlates with good RNG. Therefore, the sample size $N$ is not fixed in advance.
- **The Fix:** Compute the probability that a fair sequence of length $N$ achieves a binomial $p$-value $\le p_{\text{Dream}}$ at **any** point $n \le N$.
- **The Algorithm:** A dynamic programming table (a modified Pascal's triangle) tracking the probability mass of $(n, k)$ states. Whenever a state crosses the $p$-value threshold, its probability mass is removed (zeroed out) and added to the running total so it is never double-counted in later rows.
- **Corrected Values:**
  - Pearls: $5.65 \times 10^{-12} \longrightarrow \mathbf{1.22 \times 10^{-11}}$
  - Blaze Rods: $8.79 \times 10^{-12} \longrightarrow \mathbf{4.72 \times 10^{-11}}$

### 2.2 Stream Selection Bias (Section 8.2)
- **The Problem:** The 6 streams were chosen *because* they looked lucky.
- **The Fix:** Dream had $n = 11$ total 1.16 streams. The number of contiguous stream windows (of length $\ge 1$) is:
  $$m = \binom{11}{2} + 11 = \frac{11(11+1)}{2} = 66$$
  Using a Šidák-style upper bound (valid because overlapping windows are positively dependent):
  $$p_{\text{stream}} \le 1 - (1 - p)^{66} = 1 - \left(1 - 1.22 \times 10^{-11}\right)^{66} \approx \mathbf{8.04 \times 10^{-10}}$$

### 2.3 Runner Selection Bias (Section 8.3)
- **The Problem:** Dream was scrutinized out of the entire speedrunning community.
- **The Fix:** Assume a generous upper bound of $n = 1{,}000$ active runners who could have been investigated similarly:
  $$p_{\text{runner}} \le 1 - (1 - p_{\text{stream}})^{1000} = 1 - \left(1 - 8.04 \times 10^{-10}\right)^{1000} \approx \mathbf{8.04 \times 10^{-7}}$$
- *Note:* Stream and runner selection were **not** applied to blaze rods, because blaze rod drops were only checked *after* the pearl rates had already flagged those specific streams.

### 2.4 Combining $p$-Values & P-Hacking (Section 8.4 & 10.2.3)
1. **Fisher's Method:** Combine the fully corrected pearl $p$-value and the stopping-corrected blaze rod $p$-value:
   $$z = -2 \Big( \ln(p_{\text{pearls}}) + \ln(p_{\text{rods}}) \Big)$$
   Under the null hypothesis, $z \sim \chi^2_4$ (4 degrees of freedom for 2 tests):
   $$p_{\text{combined}} = 1 - F_{\chi^2_4}(z) \approx \mathbf{1.473 \times 10^{-15}}$$

2. **Bonferroni Correction (P-Hacking):** To account for an investigator checking multiple RNG mechanics (pearls, rods, obsidian, string, flint, iron golems, eye breaks, etc.), the authors assumed $10$ plausible targets, giving $10 \times 9 = 90$ ordered pairs:
   $$p_{\text{final}} = p_{\text{combined}} \times 90 \approx \mathbf{1.326 \times 10^{-13}} \quad \left(\approx \mathbf{1 \text{ in } 7.5 \text{ trillion}}\right)$$

---

## 3. Minecraft RNG Code Analysis (Section 9)

To rule out game bugs or PRNG bias, the report audited Minecraft 1.16.1's Java source code:
- **Loot Tables:** Confirmed `piglin_bartering.json` gives ender pearls weight $20 / 423$ and `blaze.json` uses a uniform distribution over $\{0, 1\}$.
- **Java's `Random` (48-bit LCG):**
  $$\text{seed}_{n+1} = (25214903917 \cdot \text{seed}_n + 11) \bmod 2^{48}$$
- **Bartering:** Uses the *World RNG* via `nextInt(423)`. Because $423$ is odd (coprime to $2^{31}$), low-bit periodicity in the LCG cannot bias the output, and the World RNG is called $6{,}000\text{–}9{,}000$ times per tick in the Nether (adding massive entropy).
- **Blaze Drops:** Instantiates a brand-new `new Random()` on every blaze kill, seeded via `seedUniquifier() ^ System.nanoTime()`, and calls `nextInt(2)` (which reads the 48th/highest bit, period $2^{48}$).
- **Conclusion:** Bartering and blaze drops use completely independent RNG paths; no natural bug could simultaneously bias both.

---

## 4. Critiques, Bugs, & Improvements (6 Years Later)

### 4.1 The "Career Length" Flaw in Runner Selection (Section 8.3)
The paper argues that a runner's career length doesn't matter because it's already folded into $p$. However, in Equation (13), they applied $1 - (1 - p_{\text{stream}})^{1000}$ using **Dream's** $11$ streams ($66$ windows) for all $1{,}000$ runners. A runner with $100$ streams has $\frac{100 \times 101}{2} = 5{,}050$ consecutive windows, not $66$. Accounting for the actual distribution of stream counts across the community would loosen the final bound by 1–2 orders of magnitude (still astronomically small, but mathematically cleaner).

### 4.2 An Off-by-One Bug in Appendix C (`Corrections.java`)
In the Java code on pages 28–29 of `dream.pdf`:
- `significantCutoffs[N]` stores the **first** number of successes `sucTrials` whose binomial $p$-value is $\le \text{targetP}$.
- However, in `genNthRowOfPascalWithCutoffs` (line 96):
  ```java
  if (i <= significantCutoffs[N]) { ... } else { result[i] = BigDecimal.ZERO; }
  ```
  Because it uses `<=` instead of `<`, it **keeps** `i == significantCutoffs[N]` instead of absorbing/zeroing it out. It's a minor off-by-one bug in the stopping-rule DP, though it does not change the overall conclusion.

### 4.3 Frequentist $p$-Values vs. Bayesian Inference
The paper computes $P(\text{data} \mid \text{innocent})$, not $P(\text{cheating} \mid \text{data})$. Statisticians (notably Andrew Gelman) pointed out that a **Bayesian likelihood ratio** comparing $H_0$ (vanilla rates) against $H_1$ (modded rates) with a reasonable prior on cheating:
- Directly answers the question people actually care about ("What is the probability he cheated?").
- Avoids the Prosecutor's Fallacy.
- Relies far less on ad-hoc guesses for "how many runners" or "how many RNG mechanics."

### 4.4 Fisher's Method on Discrete, Inflated $p$-Values
Fisher's method assumes the input $p$-values are continuous and $\text{Uniform}(0,1)$ under the null hypothesis. Feeding it discrete binomial $p$-values that have already been inflated by Šidák upper bounds makes the $\chi^2_4$ distribution **super-uniform** (conservative in Dream's favor, but technically approximate).

### 4.5 Modern Alternative: Anytime-Valid Inference (e-values / Martingales)
In 2020, the team had to build a custom Pascal-triangle DP ("Shifty Sam") to handle optional stopping. Using modern **e-values / test martingales**, optional stopping is handled automatically by construction—you can stop at *any* barter or blaze kill and the bound remains strictly valid without needing to simulate a worst-case investigator.

### 4.6 Effect Size & Per-Stream Consistency
The report focused almost exclusively on rejecting the null hypothesis ($p$-values) rather than estimating the **effect size**. Estimating confidence/credible intervals for Dream's actual drop rates ($\approx 16\%$ pearls, $\approx 69\%$ rods) and showing that the elevation was **consistent across all 6 streams** (rather than one freak spike) is both more intuitive for a general audience and directly matches the modded loot-table weights Dream later confirmed in May 2021.
