I approve these edits (edit, merge, delete slides 14-18 only). Part 3: Stage 3 (PPO) and Stage 4 (MAPPO). Do NOT touch slide 13 or anything before it, or anything after slide 18. Keep the deck design, kicker style, footer and right-side pictures. Check each slide right before editing. Batch, then one screenshot per final slide.

Audience: families + panel. Plain words. NO codes like V1/V4, B0/B1, H1/H2, "15 inputs", "cmd_vel", "obs", hyper-parameters. Say "Version 3", "Version 4". Use only the numbers below.

Names to use everywhere:
- "the original driver" (= old CyberScape driver, B0)
- "hand-written rules" (= B1)
- "our learned driver" (= PPO Version 4)
- "the gap controller" (one name, always)

=== Slides 14 + 15 → ONE slide: "Stage 3 · PPO: One Robot Learns to Drive" ===
Kicker: "STAGE 3 · LEARNING TO DRIVE"
Problem line (top): "The original driver went straight and stopped at any obstacle: it got stuck in 49 of 70 test runs."
How it works: keep the numbered boxes but ONLY the short labels, no small text under them, e.g.
 1 Goal  →  2 What the robot sees (laser + goal)  →  3 PPO brain  →  4 Move (forward · left · right · stay)  →  5 Safety check
The journey (one compact row/timeline, not a table): "6 training versions, each one harder than the last":
 Version 1–2: learn to reach a goal, then add the laser to see obstacles
 ★ Version 3: practised in a full-size copy of our lab with noisy sensors (≈1 million steps, ~3 days)
 ★ Version 4 (final): practised in random clutter (≈1.6 million steps)
Mark Version 3 and Version 4 as the key ones. Nothing else per version.
Result line (big, accent): "Reached the goal in 83% of runs, vs 30% for the original driver."
Delete the old slide 15 after merging.

=== Slide 16 → "Stage 3 Results: Learned vs Original Driver" ===
Rebuild the chart in plain words. Grouped bars, 2 drivers only (drop hand-written rules from the chart, or mention it in one small footnote: "hand-written rules: 20–30%"):
 Categories (x-axis labels):
  "Rooms like training" — original driver 30%, our learned driver 83%
  "Rooms never seen before" — original 35%, learned 80%
  "Noisy laser" — original 25%, learned 85%
 Bar colours: grey for the original driver, the deck accent for our learned driver; value labels on top of bars.
 Side box, 3 short lines:
  "70 test runs per driver, same fixed scenarios for both"
  "Stuck: original 49 of 70 → learned 2 of 70"
  "Trade-off: the learned driver is slower and more careful (about 1 minute per goal vs 13 s)"
Remove any table with B0/B1/V3 rows and any statistics jargon (sign test, p-values); one small footnote "The improvement is statistically significant" is fine.

=== Slides 17 + 18 → ONE slide: "Stage 4 · MAPPO: Two Robots as a Team" ===
(If 17 and 18 already split method/results well, you may keep two slides, but each must be short. Prefer one.)
Kicker: "STAGE 4 · TEAMWORK"
Problem: "Two good drivers still block each other in doorways and narrow passages."
Fix (3 short bullets):
 • Train both robots together (MAPPO), starting from our best single driver
 • Each robot knows where its teammate is
 • The gap controller: if a robot is stuck in a gap, a simple helper briefly steers it through, then hands control back
Results (3 big number tiles, 100 test runs each, simulation):
 "Both robots reach their goals: 57% → 72%"
 "Collisions: 23% → 15%"
 "Doorway alone: 0% → 47% with the gap controller"
Small line under tiles: "Compared with two copies of the single-robot driver."
Remove version names (coop, kl05, V5, IPPO, critic sizes), training settings and long tables. Delete the leftover slide if merged.

Final order: ... 13 (unchanged) → Stage 3 PPO → Stage 3 Results → Stage 4 MAPPO → then whatever came after old slide 18, unchanged. Remove any leftover copies. Stop and show me.
