# Deck brief for the browser Claude

You edit the Google Slides deck "thesis 2 Dema trial":
https://docs.google.com/presentation/d/1PmmzJ1dhY1PfHjEL01qex6sjeVLbKkX4HeB9jos5PKM/edit
Instructions arrive part by part (from the user, or relayed by the VS Code Claude). Do only the part asked, then stop and show the user.

## Rules
- Keep the deck's design and the main pictures on the right of slides (drone, lab, sim TurtleBots). Never remove them.
- Check a slide right before editing it; teammates edit the deck at the same time.
- Few screenshots: batch the edits for a part, then one check per slide.
- Never paste API keys or passwords anywhere.
- Footer: "OmniSwarm · AUC × Siemens · 2026".

## The project (one paragraph)
Multi-robot search and rescue, AUC × Siemens. A rescuer types a mission; CyberScape (an LLM planner built by an earlier AUC team, Cohere LLM) writes a phase-by-phase plan for each robot; our shared-autonomy layer lets a person approve/reject/modify the plan and pause or take over a robot; the robots drive with reinforcement learning (PPO for one robot, MAPPO for two), trained in Isaac Sim, then run on two real TurtleBot3 Burgers. Robot 1 (scout) has the camera and confirms survivors with a vision AI; Robot 2 (medic) delivers first-aid kits.

## Verified numbers (use only these)
- Incident: NIOSH FACE F2008-06, Pennsylvania 2008 — volunteer firefighter died trying to rescue a trapped resident, who also died. WMO: ~5x more weather/climate disasters per decade than in the 1970s.
- Shared autonomy: in a live LLM two-robot plan a person caught 2 mistakes (robot looks for a survivor before driving there; other robot never returned); after fixes 5/5 phases, 4/4 survivors.
- PPO ladder: V1 goal only (15k steps); V2 adds laser sectors (170k); V3 real-size noisy lab (1.0M); V4 random clutter (1.57M). 70 seeded episodes: old driver B0 30% success (stuck 49/70), V3 57%, V4 83% (normal layouts). Trade-off: V4 slower, median 64 s vs 13 s.
- MAPPO: both robots reach goal 57% (two V4 copies) -> 72% (MAPPO V5), 100 episodes; collisions 23% -> 15%. Doorway alone: 0% -> 47% with the gap controller (takes over briefly when a robot is stuck, then hands back).
- Sim missions: hard earthquake 7/7 phases, 4/4 survivors; LLM-planned 5/5, 4/4.
- Real robots: missions completed, no collisions between robots, both survivors confirmed by camera, kits delivered. (No numbers on the real-results slide.) The real two-survivor plan was hand-written in CyberScape format, not LLM-generated.
- Do not use "48% deadlocks" (unverified).

## Media
- Teaser 10 s: ~/Downloads/teaser_10s.mp4
- Isaac Sim 1 min: ~/Downloads/isaac_sim_mission_1min.mp4 (Drive: https://drive.google.com/file/d/1GbS1sZv43cxRgiXKPsZMtcEA0C2xLq2o/view)
- Real demo 70 s: ~/Downloads/robots_rescue_mission_story.mp4 (Drive 720p: https://drive.google.com/file/d/1MEzQiSnxKqewVjaYJrHDYDS55LA1-YW6/view)

## Agreed order
Part 1 Why: Title; The Incident; The Goal (+teaser).
Part 2 How it works: Say it → Plan it → Approve it → Do it; Two ideas you need (RL, MAPPO); Objectives & specs.
Part 3 What we built (problem → build → result): CyberScape; Shared autonomy; PPO; MAPPO; Everything together (architecture + sim video); Real robots.
Part 4 Proof: Testing (5-level ladder); Demo video; Results & Achievements.
Part 5 Impact: Empowerment (own slide); Future work & thank you.
