I approve these edits. Part 3, first two stage slides. Do not touch other slides (the "What We Built" divider at slide 9 is mine, keep it). Keep the deck design, kicker style, footer and right-side pictures. Check each slide right before editing. Batch the work, then show me one screenshot per slide.

=== SLIDE 11 — Stage 1: CyberScape ===
Kicker (small, accent colour): "STAGE 1 · THE FOUNDATION"
Title: "CyberScape: From Plain Words to a Plan for Every Robot" (keep)
KEEP the 4 numbered cards (Mission text → High-level plan → Low-level plan → Verify & dispatch) as "how it works". Small wording fixes only: write "the AI (a large language model, Cohere)".
REMOVE: the whole "EXAMPLE · OUR 13-PHASE REAL RESCUE PLAN" table, the "WHAT THESIS II CHANGED" box (Before/B0, Now, Planning stays the same), and the line "Upgrade for the LLM to be Ollama".
ADD in that freed space, two compact boxes side by side:
 Left box — "Built at AUC before us" (one line): "CyberScape was created by an earlier AUC team for drones and robot dogs; we built on it."
 Right box — "What we added to CyberScape (Thesis I)", 4 short bullets:
  • Refactored the planner core: words → phases → robot commands, with plan checking
  • Switched the AI from a local LLaMA model to Cohere for reliable, structured plans
  • Added TurtleBot3 as a new robot type, with commands: move_to_point, look_at, scan_with_lidar, detect_with_camera, deliver_kit
  • Built an Isaac Sim digital twin of our lab, and ran the same plans on the real TurtleBot3 and PuppyPi
Bottom line (small, result/problem in accent colour): "Result: one mission in words → a plan for each robot.  The gap: no human check before the robots move, and the robots could not drive reliably through clutter → Stages 2 and 3."
Do not mention B0 on this slide.

=== SLIDE 12 — Stage 2: Shared Autonomy ===
Keep the current slide's good structure, but make it follow problem → build → result and add the dashboard screenshot.
Kicker: "STAGE 2 · A PERSON IN THE LOOP"
Problem (one line): "An AI plan can be wrong, and nobody checked it before the robots moved."
Build (short): a person can Approve, Fix (ask for a change in plain words) or Reject the plan; during the mission they can Pause all, or Take manual control of one robot and release it back. Keep the plan-state flow if the slide already has one (Pending → Approved / Rejected / Modified), compact.
ADD the screenshot: file ~/Downloads/hitl_dashboard.png (our real CyberScape HITL dashboard: Plan Review, Fleet Status, Manual Control, Generate New Mission Plan). Upload it and place it as the large visual on the slide with a thin border and caption "Our shared-autonomy dashboard". If there is not enough room, remove the least important text from the existing slide rather than shrinking the screenshot to unreadable size.
Result box (accent colour): "Live test: the AI planned a two-robot mission from plain text and made 2 mistakes (a robot looked for a survivor before driving there; the other robot never came back). The review step showed both; the run completed 5/5 phases with 4/4 survivors found. Lesson: AI plans can be wrong, so a person must check them."
Remove anything that repeats Stage 1 or later stages.

Then stop and show me both slides.
