# Generation reliability — results of the main run

Preregistration: [`PREREGISTRATION.md`](PREREGISTRATION.md). Sample size locked before the first main prompt:
[`FREEZE-N.md`](FREEZE-N.md) (n = 100 per game). Run: 300 attempts, 2026-11-04 16:20Z to 2026-11-08 06:06Z, `gpt-6-astra`
at `xhigh` through the Codex CLI 0.163.0, the authors' Experiment 5 prompts byte for byte, one isolated CODEX_HOME per
attempt. Every attempt record, event stream, parsed network and 1,000-episode score file is in
[`attempts/main/`](attempts/main/); the analysis output is in [`reports/main/`](reports/main/); the pilot (9 attempts,
excluded from inference) is in [`attempts/pilot/`](attempts/pilot/).

## Outcomes of the 300 attempts

Under the frozen reader, 297/300 submissions were evaluable and 293/300 were clean during this 3.6-day run, with
first-half versus second-half counts of 147/150 versus 150/150 evaluable and 143/150 versus 150/150 clean; these pooled
rates describe the observed window, and the early concentration of failures raises an exchangeability concern, so the
reported Wilson intervals should be treated as nominal binomial intervals rather than evidence of stable reliability
over time.

The three non-replies were transport failures (attempts 84, 88, 103: the service reported the model at capacity twice,
and one stream failed); they count as submitted non-replies and were never re-run. No attempt was refused before
sending and the run never paused. The four non-clean replies (13, 19, 70, 102) all used one statement form,
`W1[strided range] += [list]`, which the frozen reader rejects — see *Reader rule* below.

## Preregistered endpoints (frozen reader; bracketed values from the alternative reader where they differ)

| | Breakout | Seaquest | Asterix |
|---|---|---|---|
| submitted / replied | 100 / 99 | 100 / 100 | 100 / 98 |
| evaluable rate (Wilson 95%) | 99/100 = 99.0% (94.6–99.8) | 100/100 (96.3–100) | 98/100 = 98.0% (93.0–99.4) |
| clean rate | 97/100 = 97.0% (91.5–99.0) [99/100] | 98/100 = 98.0% (93.0–99.4) [100/100] | 98/100 = 98.0% (93.0–99.4) |
| 10,000-step means over evaluable networks: median (IQR), min–max | 467.0 (409.5–512.8), 0.0–635.2 [min 92.4] | 20.41 (11.56–33.70), 1.33–80.98 [21.01 (11.61–34.27)] | 60.72 (48.08–68.91), 13.0–102.2 |
| released network on the same seeds, mean (SE) | 505.33 (7.76) | 51.03 (1.34) | 53.26 (1.08) |
| generated networks the released one exceeds | 70 of 99 (percentile 0.707) | 95 of 100 (0.950) [94, 0.940] | 35 of 98 (0.357) |
| attempt-level percentile (non-evaluable counted as below) | 0.710 | 0.950 [0.940] | 0.370 |
| preregistered claim "released ≥ 90th percentile" (requires released above all) | not allowed | not allowed | not allowed |
| networks above the 100M PPO mean | 97/99 = 98.0% (92.9–99.4), near boundary 0 [99/99] | 93/100 = 93.0% (86.3–96.6), near 1 | 93/98 = 94.9% (88.6–97.8), near 0 |
| networks above the 500M PPO mean | 97/99 = 98.0% (92.9–99.4), near 0 [99/99] | 0/100 (0.0–3.7), near 0 | 59/98 = 60.2% (50.3–69.3), near 9 |
| between/within variance ratio (paired seed panel) | 0.277 [0.204] | 0.493 [0.510] | 0.267 |

The five Seaquest networks above the released one: attempts 145 (80.98), 143 (68.12), 276 (60.45), 124 (52.48),
262 (52.36). "Above the PPO mean" compares a generated network's 10,000-step mean with the authors' reported best-seed
PPO mean at that budget, using their SEs for the boundary flag; it is never phrased as beating PPO.

**Reading.** On the frozen evaluation panel, the released networks exceed 70/99, 95/100 and 35/98 generated networks
(empirical percentiles 70.7%, 95.0% and 35.7%). None satisfies the preregistered sufficient condition for asserting a
population percentile of at least 90%. These observations establish neither the model's maximum attainable performance
nor the authors' selection process. Breakout's best separate attempt (248) scores 635.2 against the released 505.3;
in Asterix, 63 of 98 separate attempts score above the released network. The oracle check — re-scoring the three
released networks with `score_networks.py` reproduces the committed `results/<game>.episodes.json` on 1,000/1,000
episodes per game — confirms that released and generated networks share the seed panel ([`sensitivity/oracle/`](sensitivity/oracle/)).

## Descriptive findings (not preregistered)

**Outcome-identical groups in Breakout.** Using equality of the 10,000-step return and recorded episode length, 21 of
99 Breakout networks form eight groups with at least 950/1,000 matching episode summaries for every within-group pair:
[6, 56, 222], [17, 58, 146, 258], [40, 69], [46, 115, 293], [72, 74], [107, 215, 290], [133, 254], [161, 233]. Attempts
46, 115 and 293 match the released network on 999, 971 and 970 such summaries (complete retained records: 999, 966,
965). No two tensors are identical; the smallest maximum absolute weight difference over Breakout pairs is 88.5.
Seaquest and Asterix have no pair reaching 500 matching summaries. 101 Breakout reply pairs share a contiguous
substring of at least 200 characters (longest, 897 characters, between attempts 6 and 146), against 14 in Seaquest and
31 in Asterix; no two replies are identical.

An action-level comparison from the retained weights and seeds ([`sensitivity/action_level/`](sensitivity/action_level/);
both policies driven from the same environment seed and action-RNG draw, stopping at the first differing sampled action;
50 episodes, cap 10,000): for the two tested within-group pairs, 6–56 and 107–215, the sampled actions never differed in
any episode (max |Δp| 2.1×10⁻¹¹ and 4.13×10⁻⁹ — agreement on these episodes, not a proof of identical policies).
**Attempt 46 implements a different stochastic policy from the released network: their sampled actions differ in 16 of
the 50 checked episodes, while their complete retained outcome records match on 999 of 1,000 episode indices**, including
all 16 episodes in which the actions diverged. Attempts 115 and 293: 7/50 episodes without an action difference;
controls 248 and 6: 0/50 and 2/50. Nothing here identifies a circuit, and the decode of the released Breakout network in
[`../decode/`](../decode/) is not transferred to any generated network.

**Horizon censoring is population-wide in Breakout.** Across the 99 evaluable Breakout networks, median censoring at
10,000 steps is 0.557 (IQR 0.413–0.699); 63/99 have more than half their episodes still running at the cap. Among the 98
networks with a nonzero 10,000-step mean, the median ratio of the 30,000-step mean to the 10,000-step mean is 1.88 (IQR
1.62–2.20; attempt 102's 0/0 is the only exclusion). No Seaquest or Asterix episode reaches 10,000 steps.

**Brick channel.** Of 99 Breakout networks, 56 have exactly zero brick-channel input weights (as the released network
does) and 43 have nonzero brick-channel input weights; their median scores are 446.2 and 510.8. The highest-scoring
network (248, 635.2) has nonzero brick-channel weights; attempts 188 and 241, both with zero brick-channel weights, are
also in the top five. Descriptive associations; nonzero input weights do not by themselves show that brick information
is used downstream.

## Exchangeability diagnostics (reported, not corrected)

Spearman ρ of wall seconds with attempt index: −0.32 / −0.36 / −0.36 (Breakout / Seaquest / Asterix); attempts got
faster (Breakout median wall 881 s over the 50 submissions with index ≤ 150, 655 s over the replies after). ρ of the
10,000-step mean with index: 0.005 / 0.078 / 0.051; per-UTC-day medians 456–491 / 16–26 / 57–63. `cached_input_tokens`
median 2,432 in every game (maximum 25,728). The exported event streams carry no model/build/tier field; the per-attempt
session logs record `"model":"gpt-6-astra"` and `cli_version 0.163.0` in 300/300 attempts; backend build and service
tier are not observable. A CLI notice ("Code Mode is unavailable … code-mode host is disabled") appears in all 309 pilot
and main event streams with no between-attempt variation; its effect on the turn is unverified. Stream reconnects in
3 of 300 (102, 103, 104). **All seven adverse outcomes** (three transport failures; four non-clean replies) occur at
index ≤ 103: under exchangeability the probability that all seven fall in the first half is C(150,7)/C(300,7) = 0.0073
(the tighter cut at 103 is post hoc: 0.00049). This is an exchangeability concern about the failure processes over the
window; it does not establish nonstationarity or dependence, and the near-zero score correlations do not rule out every
order effect on the score distribution.

## Reader rule — a limitation found after the run, with a labelled sensitivity

The prompt's only compound-operator example is `W3[:, 2] *= 2  # scale (also += and -=)`, and it says a statement that
cannot be read is skipped. The frozen reader ([`../edits_parser.py`](../edits_parser.py), byte-identical at the
preregistered commit `61c4291`, the run-time commit `4bc80b3` recorded in every attempt, and the current head) accepts
`=` with a scalar, a 1-D list of the selected count or a 2-D list of the block's shape, and `+=`/`-=`/`*=` with a scalar
only. Four replies, and no others, used `W1[strided range] += [list]`: Breakout 13 (18 statements skipped), Breakout
102 (30), Seaquest 19 (1), Seaquest 70 (22) — the four non-clean replies, and the two Breakout networks that do not play
(0.91 and 0.00). Scalar-only compound operands are a defensible conservative reading of the prompt, but the prompt does
not uniquely require them: it permits list assignments and says "also += and -=" without restricting operands. The
authors' released replies contain no compound operator (0 of 92 / 122 / 55 statements), so they cannot adjudicate; the
authors' reader is not published.

The preregistration freezes the reader after the first attempt and makes a later-found reader issue a reported
limitation, so **the frozen reader defines the primary estimand; the alternative reader quantifies sensitivity.** The
alternative reader accepts a list of the selected shape for compound operators and is otherwise identical
([`sensitivity/relaxed_plus/`](sensitivity/relaxed_plus/)); re-reading the four replies and scoring on the same seeds:
13: 0.91 → 396.03 (SE 5.84); 102: 0.00 → 144.56 (4.54); 19: 7.68 → 7.77 (0.30); 70: 8.64 → 70.63 (1.52). The full
analysis with those four score files substituted is in [`reports/sensitivity_relaxed/`](reports/sensitivity_relaxed/):
Breakout thresholds 99/99, minimum 92.4, variance ratio 0.204, released percentile unchanged (0.707); Seaquest median
21.01, six networks above the released one (0.940), variance ratio 0.510; the claim status is unchanged in every game.

## What is not claimed

Nothing about other models, prompts or thinking budgets; nothing about argmax action selection (not run); no causal
reading of brick-channel use, group membership or reply length on score; no three-game simultaneous statement about the
released networks' percentiles; "separate generation attempts", not "independent generations", since the order effect
above puts exchangeability in question. The PPO thresholds are the authors' published constants; their raw records are
not available here.
