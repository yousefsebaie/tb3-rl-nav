I approve these edits (duplicate, move, delete, edit slides) for this part. Part 2, continued. Do not touch Part 1 or the two slides you just built ("How It Works" divider and "The Simple Flow"). Keep the deck design and the right-side pictures. Check each slide right before editing it. Batch the work, then show me one screenshot per slide.

=== SLIDE C (new, right after "The Simple Flow"): "Two Ideas You Need" ===
Kicker: "HOW IT WORKS · TWO KEY IDEAS". Two equal cards side by side, each with a small simple icon/picture at the top (e.g. robot + reward star for RL; two robots + a coach/whistle for MAPPO). Short plain text only.

LEFT card — "Reinforcement Learning (RL)"
- "The robot learns by trying, like learning a sport."
- Loop graphic (small, 3 steps in a circle): Sees (laser + goal) → Acts (forward, turn left, turn right, stay) → Gets a score (+ closer to the goal / reaching it, − crashing).
- "Repeated over a million steps in a simulated copy of our lab (Isaac Sim)."
- Footer line in accent colour: "In our project: PPO, the RL method that teaches one robot to drive."

RIGHT card — "MAPPO: Two Robots Learn Together"
- "Multi-Agent PPO: robots practise together, so they learn to share space instead of blocking each other."
- Two tiny labelled boxes:
  "Training — with a coach: a shared critic sees the whole field and tells the team what worked."
  "Mission — no coach: each robot decides alone from its own laser and its teammate's position."
- Footer line in accent colour: "In our project: two TurtleBots crossing doorways and passing each other safely."

Do NOT write that MAPPO gives continuous/smooth steering (our robots choose among 4 moves). No comparisons with QMIX/MADDPG, no VLA material.

=== SLIDE D (rework the existing "Objectives and Hypotheses" slide): "Objectives & Research Question" ===
Remove the Hypotheses part from this slide (we will reuse it later in Results; if you want, duplicate the original first and move that copy to the very end of the deck as a hidden backup slide).
Top band (full width, highlighted box): RESEARCH QUESTION —
"Can a team of robots, planned by an AI and supervised by a person, find survivors and bring help through cluttered spaces more reliably than scripted driving?"
Below: OBJECTIVES, one per stage, each with a coloured number circle (same colours as the Simple Flow boxes where they match):
 Stage 1 (grey, marked "foundation — built at AUC before us"): CyberScape turns a mission in words into a plan for each robot.
 O1 Shared autonomy: keep a person in control of every plan, before and during the mission.
 O2 PPO: replace scripted driving with learned driving that reaches more goals.
 O3 MAPPO: make two robots coordinate in shared space (doorways, crossings).
 O4 Integration: run full rescue missions end to end in simulation.
 O5 Real robots: run the rescue on two real TurtleBots — confirm survivors by camera, deliver first aid.
Keep it to one line each; no extra paragraphs.

=== SLIDE E (new, right after D): "System Specifications" ===
Kicker: "HOW IT WORKS · WHAT WE BUILT ON". A clean 2-column table (Part | Specification), header row in the deck's dark colour, alternating light rows:
 Robots — 2 × TurtleBot3 Burger: Raspberry Pi 4, 360° LiDAR, wheel odometry; camera on Robot 1 (scout); Robot 2 (medic) carries first-aid kits
 Planner — CyberScape: an AI (a large language model, Cohere) writes the phase-by-phase plan
 Human in the loop — Shared-autonomy dashboard: approve / fix / reject plans, pause or take over a robot
 Driver — RL policy (PPO → MAPPO): laser + goal in, 4 moves out, a decision about every 0.5 s
 Teamwork — robots share positions over Wi-Fi 10× per second; each plan phase starts together
 Perception — camera picture checked by a vision AI; LiDAR measures where the survivor is
 Training — NVIDIA Isaac Sim digital twin of our lab
If an existing slide already has specifications, reuse it for this instead of making a new one, and delete only duplicates you created.

Final order after this part: Title, The Incident, The Goal, How It Works (divider), The Simple Flow, Two Ideas You Need, Objectives & Research Question, System Specifications, then the rest unchanged. Remove any leftover copies you made. Then stop and show me.
