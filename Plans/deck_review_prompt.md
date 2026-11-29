I approve small fixes in this review. Do a full review of the whole deck, slide by slide, and fix small problems directly. Do NOT move, add or delete slides, do NOT change the design, pictures or videos. (Page numbers: fix them as in section 0.) For anything bigger than a small fix, list it for me instead.

=== 0. Page numbers (do this first, I approve it) ===
The page numbers are wrong on all slides. Remove EVERY existing page number (typed text boxes and any inserted slide-number fields), on every slide. Then number again from the very first slide: slide 1 shows 1, slide 2 shows 2, and so on to the last slide, in the small corner position the deck already uses. Prefer Insert > Slide numbers > Apply to all (automatic, stays correct if slides move); if the theme has no slide-number spot, add one small text box per slide in the same place and style. Afterwards check a few slides (first, middle, last) to make sure each number matches its real position and nothing shows twice.

=== 1. Captions (rewrite, keep the meaning) ===
- Simulation video slide: the caption under the video was typed by me. Rewrite it as one clean, short caption in the deck's caption style (small, grey or italic). Example shape: "Isaac Sim: two robots run a full earthquake rescue mission, find every survivor and return, sped up to 1 minute."
- Slide 19 (rescue mission screenshot): I typed text on/near the screenshot. Turn it into a neat caption, same style, one or two short lines, readable. Example shape: "Our real lab set up as a disaster site: rubble, a narrow door, and two survivors (BOB and BOB2)."
Keep my facts; only fix the wording, grammar and style.

=== 2. Check every slide for ===
- Spelling and grammar (e.g. "CyberScape" not "Cyberspace"; "TurtleBot3"; "MAPPO"; "PuppyPi"; "Isaac Sim").
- Leftover teammate notes, placeholders, "TODO", stray lines (like "Upgrade the LLM to Ollama").
- Codes the audience won't understand: B0, B1, V1–V5, H1–H4, IPPO, kl05, obs, cmd_vel. Replace with plain names: "the original driver", "hand-written rules", "our learned driver", "Version 3/4", "the team driver (MAPPO)", "the gap controller".
- Number consistency, only these: original driver 30% vs learned 83% (70 runs), stuck 49 of 70 → 2 of 70; MAPPO both reach goals 57% → 72%, collisions 23% → 15%, doorway 0% → 47% (100 runs); live AI plan made 2 mistakes, run finished 5/5 phases, 4/4 survivors. Flag "48% deadlocks" or any other number not in this list.
- The same term used the same way everywhere ("the AI (a large language model)", "the gap controller", "Robot 1 (scout)", "Robot 2 (medic)").
- Text overflowing boxes, overlapping items, misaligned cards, tiny unreadable text, inconsistent fonts/colours, missing kicker/footer on content slides.
- Kickers/section labels match the order: Why → How It Works → What We Built (Stages 1–6) → Proof → Impact.

=== 3. Report ===
Fix the small issues, then give me a short table: slide | what you fixed. Then a short list: bigger issues you did NOT fix + your recommendation. Finish with an overall verdict (is the deck ready, what are the top 3 things to improve) and a rough talk time estimate for 20 minutes.
