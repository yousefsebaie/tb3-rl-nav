I approve these edits (edit, merge, add, delete) from the slide after the simulation video to the end. Do not touch anything before it. The user edited slides recently: read the CURRENT content of each slide first and build on it. Keep the deck design, kicker style, footer and right-side pictures. Plain words for families + panel: NO codes (B0, B1, V3, V4, H1, H2, IPPO, kl05), no jargon. Batch the work, then one screenshot per final slide.

Names used everywhere: "the original driver", "hand-written rules", "our learned driver (Version 3 / Version 4)", "the team driver (MAPPO)", "the gap controller".

=== 1. Merge slide 18 ("Results: Real Robots Achieved All Real Missions") + slide 21 ("Reality Surprised Us 4 Times") → ONE slide ===
Title: "Stage 6 · Real Robots"   Kicker: "STAGE 6 · FROM SIMULATION TO OUR LAB"
Left — "What the real robots did" (no table; the table comes later):
 ✓ Real rescue missions completed
 ✓ Survivors confirmed by the robot's camera
 ✓ First-aid kits delivered
 ✓ No collisions between the robots
Right — "What surprised us, and how we fixed it" (3 short points, problem → fix):
 • The robots didn't show up clearly on each other's laser → each robot now shares its position, and its teammate is drawn into the laser picture.
 • The second robot didn't drive like the first (its motors were set up differently) → we reconfigured its motors; both now drive the same.
 • No GPS indoors: each robot tracks its own position from its wheel movement → (reuse the fix already written on slide 21, in one plain line).
Then delete the old slide 21 (and old 18 once merged).

=== 2. Slide 22 → "Full Mission Results" ===
Remove the "Live LLM plan" and "human gate" parts. Two side-by-side tables only, no fractions like 3/3 or 12/12:
 SIMULATION (Isaac Sim) — Scenario | Outcome
  Warehouse delivery | Completed
  Simple disaster | Completed, all survivors found
  Hard earthquake | Completed, all survivors found
 REAL ROBOTS (our lab) — Mission | Outcome
  One robot through the rubble | Completed
  Second robot loop | Completed
  Two robots swap places | Completed, no collision
  Disaster mission, two robots | Completed, all phases
  Two survivors: find + deliver first aid | Completed twice, both survivors confirmed by camera, kits delivered
One line under: "Every mission ran end to end, phase by phase, without anyone driving the robots."

=== 3. Testing: slides 23 + 24 ===
Slide 23 title: "How We Tested". Kicker: "PROOF". A 5-step ladder (left to right or bottom to top), each step = name + one short line + what counted as a pass:
 1 Code checks — each part tested alone; the AI brain gives the same answers on the robot as in training
 2 One robot, simulation — 70 test runs per driver on fixed scenarios; pass = goal reached, no crash
 3 Two robots, simulation — 100 test runs; pass = both reach their goals, no collision
 4 Full missions, simulation — whole rescue plans; pass = every phase done, survivors found
 5 Real robots, our lab — the same plans on two TurtleBots; pass = survivors confirmed by camera, kits delivered
Slide 24: make it light — keep only what is not on slide 23 (e.g. how runs are made fair: same fixed scenarios for every driver, new unseen rooms, noisy-laser tests). Max ~4 short lines + one visual. Replace every B0/B1/V3/V4 with the plain names. If slide 24 has nothing left after that, merge it into 23 and delete it.

=== 4. Scorecard (the hypotheses slide) → "Did It Work?" ===
Simple 3-column table: Claim | Result | Status (green "Supported" / amber "Partly")
 A person reviewing the plan catches AI mistakes | The review showed both mistakes in the live test | Supported
 Learned driving reaches more goals | 30% → 83% | Supported
 Training together reduces blocking | 57% → 72% both reach goals; not better in every test set | Partly
 The full system works on real robots | All real missions completed, survivors confirmed | Supported
No H1/H2 labels.

=== 5. Empowerment slide (new or rework existing) ===
Title: "Empowerment: Who This Helps". Short, 3 cards with an icon each:
 Rescue teams — robots go in first, so people are not put at risk
 Researchers & future AUC students — open code, documentation and a lab digital twin to build on; a research paper (keep the paper status already in the deck; if none, write "research paper in preparation")
 Any robot team — the system is flexible: the same plans run on different robots (TurtleBot3, PuppyPi robot dog), one or many
One line at the bottom about us: "We grew from using CyberScape to extending it with learning and real robots."

=== 6. Future Work (own slide) ===
Title "What's Next". 4 short items, icons, no paragraphs:
 Check signs of life (thermal camera)
 Better positioning indoors
 More robots, and different kinds together
 Faster planning by the AI

=== 7. Thank You ===
Clean closing slide: "Thank you" + one line: "Robots go in first, so rescuers don't have to." + "Questions?" Nothing else.

Remove leftover duplicates. Final order: Stage 6 · Real Robots → (Proof) How We Tested (→ 24 if kept) → Demo (if a demo slide exists, keep it where it is in this section) → Full Mission Results → Did It Work? → Empowerment → What's Next → Thank you. Stop and show me.
