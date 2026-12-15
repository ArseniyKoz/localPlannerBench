# Imitation learning

- Branch `methods/imitation_learning`, upstream base `e2d20d8`.
- MVP uses the existing acados A/B benchmark. The collector labels each disc by its proximity to the successful Full MPC plan in cold replay. The 16 seed-0 dev scenes train one small MLP, and the 16 seed-1 dev scenes validate it. Test scenes are reserved for the team comparison.
- Inference uses only NumPy and the observation; a threshold keeps a variable-sized subset in original order. Compare with Full MPC and the two built-in selectors in replay and closed-loop.
- Stock acados setup and base tests passed. Full MPC produced 3,162 successful plans and 38 status-2 failures. The labeled dataset has 27,636 rows.
- The trained 20/32/16/1 MLP reached 99.05% validation recall, 47.33% precision and 0.914 average precision. The checkpoint uses a cutoff of 0.02271749.
- Completed and verified the full 32-scene dev replay and closed-loop comparison (35,841 calls). MLP passed 1.27 vs 8.75 replay obstacles and reduced replay p95 from 12.61 to 6.72 ms. Closed-loop p95 increased from 11.22 to 19.60 ms and safe goals fell from 28/32 to 19/32. The 16 validation scenes showed the same safety regression (15/16 to 9/16).
- All 23 tests and the candidate smoke passed. Retraining reproduced identical weights. The reports, figures and verification counts are in `docs/imitation_learning/`. No test-split runs or additional models were used.

# Adaptive input gating

- Reused 3,200 paired dev replay observations for Full MPC and Closest Approach 3. Fitted weighted logistic regression on 1,024 eligible seed-0 observations. The development closed-loop sweep on seed 1 selected threshold 0.05, with 14/16 safe goals versus 15/16 for Full MPC.
- Both benchmark stages passed `verify`. On the 32 independent scenes (seeds 10–11), the learned gate matched Full MPC's 29/32 safe goals and zero collisions. Closed-loop p95 was 8.84 ms versus 9.00 ms, short of the 10% target. The gate used Full MPC on 81.6% of steps where reduction was possible. Reports and reproduction instructions are in `docs/adaptive_gating/`.
