# MotorCircuitLLM2Claude · read, rotate, act

[MotorCircuitLLM2](https://github.com/anttiluode/MotorCircuitLLM2) found that frozen Qwen3-1.7B holds a clean compass plane (0.98 alignment with a stated heading) but does not rotate it: after a requested turn the plane still points at the start. Asked to turn toward a piano on its left, it names the side correctly 32/32 times and then answers the turn correctly 4/32 times.

This repository does not try to make Qwen turn. It gives the turning to a ring, the way the fly does it.

```
sentence ──► Qwen3-1.7B ──► compass plane at block b ──► bearing phasor  z_world
                                                                     │
heading ring (bump of 64 neurons) ──────────────────► heading phasor z_head
                                                                     │
                       egocentric angle = arg( z_world · conj(z_head) )   (fly-style vector step)
                                                                     │
                       |angle| < 22.5° → straight,  > 0 → right,  < 0 → left
                                                                     │
                       a turn shifts the ring's bump by ±45°  ◄──────┘
```

Qwen never sees its heading and is never asked for a direction word. Its only job is to put "where the thing is in the world" into its residual stream, which MotorCircuitLLM2 showed it does well. The ring holds the heading and does every rotation. The bump is shifted exactly by rotating its Fourier modes, and read back from the first mode.

## Run

Use the CUDA environment from QwenMotorCircuit / MotorCircuitLLM2. The checkpoint is pinned to the same revision (`70d244cc…`). One command runs every stage and prints the summary after each one.

```powershell
git pull --ff-only
python3.13 -m pip install -r requirements.txt
python3.13 -m unittest -v test_loop
python3.13 loop.py
python3.13 plot.py
```

Results go to `results_v3`.
For less memory: `python3.13 loop.py --batch 4`. To repeat a single stage: `python3.13 loop.py --stages ego` (the `ego` and `episodes` stages need the `plane.npz` written by `sensor`). Then send back:

```powershell
git add -f results_v3/summary.txt results_v3/*.json results_v3/*.png
git commit -m "Qwen3-1.7B run 3"
git push
```

The unit tests use a tiny randomly initialised Qwen3 and a word tokenizer. They check the plumbing only.

## Run 1 (Dec 14, [results_v1](results_v1/summary.txt))

* **The closed loop works on direct wording.** Plane + ring reached 15/22 targets, against 3/22 for Qwen answering in words (told its heading every step), 2/22 for the shuffled plane and 0/22 without the ring. Only 60% of the ring's individual steps were correct, yet most walks arrived: the loop corrects its own sensor errors on the next step. On single decisions the ring arm scored 310/384 against a shuffled-plane chance line of 174/384.
* **The sensor was weaker than predicted, and the prediction was wrong.** Read at the last token of a plain sentence, the best plane sat at block 0 with validation accuracy 0.41, and depended heavily on wording (0.90 for "The well is to the north.", 0.27 for "Look north: there is the well."). Wording with no compass word was at chance (0.10-0.17, circle out of order), so the indirect episodes failed (2/10).
* **Qwen in words is left-biased.** In the single-decision test it said left 398 times out of 768, and when the correct turn was right it got 15/288. Told one 90-degree turn, it named its starting heading 21/24 times, the same frozen compass MotorCircuitLLM2 measured.
* **Two bugs on my side.** A 12-token reply budget cut off Qwen's step-by-step answers: 2-4 turn open-loop trials (23/24 unparsed each) and 220 text episode steps are invalid.

Run 2 changes two things. The plane is also read at a **probe position**, `<sentence> So the <object> is to the`, where Qwen is about to name the direction, and that position drives the ring. Text replies get 96 tokens and are parsed from a closing `Final:` line.

## Sensation · Qwen feels where things are

The ring already computes the one thing Qwen gets mirrored: where the target is relative to the body, $\arg(z_{target}\cdot\overline{z_{head}})$. `sensation.py` hands that answer to Qwen as a feeling. The angle becomes a 64-neuron bump, a small projector (64 → 256 → 2 × 2048, about 1.1M parameters) turns it into **2 soft tokens** placed inside the prompt, and Qwen stays frozen. Qwen is never told its heading or any compass word; it only has to put a sensation into words, the step it already does well (it named the correct side 32/32 times in MotorCircuitLLM2).

Training: "Where is the X?" → "The X is to my right." etc., 12 training objects, the 8 grid angles with ±8° jitter, loss on the answer only, 500 steps. Every test uses the 6 held-out objects and puts Qwen-feeling next to Qwen-told-in-words:

| Test | Sensation arm | Text arm |
|---|---|---|
| where | felt angle, "Where is the X?" (trained format) | "You are facing north. The X is to the east. Where is the X relative to you now…?" |
| side | "Is the X on my left or on my right?" (never trained) | same, told in words |
| turn | "Should I turn left or right to face the X?" (never trained) | same, told in words: the mirror test |
| spin | 1-3 secret spins of ±90 or 180 degrees, integrated by the ring | the spins told in words |
| between | angles halfway between two grid angles (never trained) | |
| controls | no sensation tokens; sensation of a random angle | |

```powershell
git pull --ff-only
python3.13 sensation.py
git add -f results_sense/summary.txt results_sense/sense.json
git commit -m "Qwen3-1.7B sensation run"
git push
```

Then talk to it (this is the video part):

```powershell
python3.13 talk.py
```

`left`, `right`, `spin 180`, `walk 3` move the body; `go well` walks to the well with the ring steering while Qwen says where the well is at every step; `look` shows the true state for the viewer; anything else is a question ("Is the lamp behind me?"). Qwen hears none of your commands, only the felt direction of whatever object your question names.

**Result (Dec 14, [results_sense](results_sense/summary.txt)).**

| Question | Felt (2 tokens) | Told in words |
|---|---|---|
| where (trained format, held-out objects) | **376/384** | 58/384 |
| spin, 1-3 secret spins | **94/96** | 9/96 |
| side (never trained) | 144/288 | 146/288 |
| turn (never trained) | 128/288: "Turn left" every time | 144/288: right turns 16/144 |
| between two trained angles | 13/48 | |
| controls on `where` | no tokens 0/384, random angle 45/384 (chance 48) | |

The token works only inside the sentence it was trained on. There, Qwen reports the felt direction almost perfectly, including after secret spins it was never told about. Outside it, the token is ignored: asked "Is the well on my left or my right?", Qwen gives the same answer for an object whatever the angle ("The well is on your right." 24 times), and asked which way to turn it says "Turn left" 288 times out of 288. Between the trained angles it produces off-topic sentences ("The well is located behind the house."). The training loss reached 0.000: with one question and one answer pattern, the projector learned 8 triggers for 8 sentences, not a direction Qwen reasons with.

Both arms say "turn left" almost always, so "turn left" looks like Qwen-1.7B's default answer to this question, not something either input produces. The ring has to own the action; Qwen can only report.

**What I expected** (written before the run). Sensation beats words by a wide margin on `where` and `spin`. On `side` and `turn`, which it was never trained on, I expect sensation to transfer, and the decisive number is `turn`: if Qwen feels "it is to my right" and then says "turn right", the mirror is gone, because Qwen never had to rotate anything. If it feels right and still says "turn left", the mirror lives in Qwen's action step itself. Both outcomes are worth knowing. The token is a learned input, so a trained-format win on `where` alone would prove little; the untrained questions, held-out objects and between-angles are the real tests.

## Run 4 · think, then read

Wording with no compass word ("toward the sunrise") reads only coarsely at the probe, because at that point Qwen has not worked out what the cue means. Run 4 lets Qwen say one sentence first ("Where is the well? Reply with one short sentence."), then reads the plane at `So the well is to the` placed **after Qwen's own words**. Qwen's words supply what it knows about the world; the plane, not its words, supplies the answer, and the ring still does every turn.

**Result (Dec 14, in [results_v3/summary.txt](results_v3/summary.txt)).** Walks: 28/32 with thinking against 25/32 without, all of the gain on wording with no compass word (6/10 against 3/10; correct steps 93/216 against 67/240). With 10 such episodes, read that as suggestive. The plane after thinking reads that wording at 0.21-0.35 (0.19-0.27 before). Qwen's sentence mostly restates the cue ("The well is in the direction of the pole star."): only 19 of 144 sentences contain a compass word, 14 of them right. One wording, "Face the sunset and you face the well.", makes it say "The well is behind you." for 6 of 8 directions. The plane still beats its words (0.21-0.35 against 0-19% correct compass words), so the geometry carries some direction the sentence never states. Compass wording is unchanged at 0.85-1.00. The limit here is a 1.7B model's knowledge of the cues, not the readout.

It reuses the run-3 plane, so only the new stage runs:

```powershell
git pull --ff-only
python3.13 loop.py --out results_v3 --stages think
git add -f results_v3/summary.txt results_v3/think.json results_v3/think_episodes.json
git commit -m "Qwen3-1.7B run 4 think"
git push
```

It reports, per wording: plane accuracy after thinking; how often Qwen's own sentence names the right compass word (if the plane only matches that, the plane adds nothing beyond reading its words); and walks for `ring` against `ring_think` on the same 32 episodes. Centring uses the same label-free validation means, recomputed with thoughts.

## Result (run 3, Dec 14, [results_v3](results_v3/summary.txt))

| Walk to the target, 32 episodes | Direct wording | No compass word | All |
|---|---|---|---|
| oracle | 22/22 | 10/10 | 32/32 |
| **Qwen's plane + ring** | **22/22** | 3/10 | **25/32** |
| Qwen's plane + noisy ring (10% bump noise per turn) | 22/22 | 2/10 | 24/32 |
| Qwen in words, told its true heading every step | 9/22 | 2/10 | 11/32 |
| shuffled-label plane + ring | | | 1/32 |
| Qwen's plane, no ring | | | 0/32 |

Single decisions (768 scenes, held-out objects): plane + ring 616, Qwen in words 421, shuffled-plane chance line 268. On compass wording alone: 377/384 against 231/384.

**Qwen in words still mirrors.** With the options now listed in random order, it picks the first-listed one only 188/768 times, so it is not copying. It is right on 195/288 scenes where the correct turn is left and 90/288 where it is right; of its 198 mistakes on right turns, 185 are "left". Its reasoning often states the geometry and then inverts it: "the gap between the sunrise and midday sun is to your right … you need to turn **left**". That is the same split MotorCircuitLLM2 found: the side is known, the action sign is wrong.

**Open loop** (identical to run 2, greedy): 5, 0, 3, 2 of 24 correct after 1-4 spoken turns, at or below the 6/24 of guessing. The ring is exact.

**The noisy ring holds** its heading well enough to lose only one walk.

**What this establishes.** Frozen Qwen3-1.7B is a good world-frame direction sensor when it is read at block ~24 at the moment it is about to name the direction (0.90-1.00 on held-out objects, 8-12 degrees error). It is a poor turner. Splitting the job, with Qwen reading and a ring rotating, takes walks on compass wording from 9/22 to 22/22 with no training of Qwen at all, only a 2-column linear readout fitted on 384 sentences. Wording with no compass word is the open problem: the plane reads it only coarsely (0.19-0.27).

## Run 2 (Dec 14, [results_v2](results_v2/summary.txt))

* **The probe position fixed the sensor.** Read at `… So the well is to the`, the plane peaks at block 24 with held-out accuracy 0.90-1.00 on every compass-word template, all 8 directions in order, mean error 8-12 degrees. Strict and centred scores now agree, so the template offsets that broke run 1 are gone. The direction is gathered late: validation accuracy is 0.2-0.35 through block 18, then 0.54, 0.65, 0.84, 0.96 at blocks 19-22.
* **The loop now reaches every direct-wording target: 22/22**, and 25/32 overall, against 1/32 with a shuffled plane and 0/32 without the ring. Single decisions: 377/384 direct (shuffled 133/384).
* **Wording with no compass word is partial.** 0.19-0.27 accuracy (chance 0.125), mean error about 62 degrees. The pole star lands near north and the "gap between sunrise and pole star" near northeast, but the midday sun does not land south (fair: that is only south in the northern hemisphere) and the west-side cues bunch together between 200 and 250 degrees. Single decisions on this wording: 239/384 against 135/384 shuffled. Indirect walks: 3/10.
* **The text arm of run 2 is invalid, my fault again.** The prompt ended with "Final: left, Final: right or Final: straight", and Qwen copied the first option: 765 of 768 replies were "Final: left". The 0/32 text walks are the creature spinning left. Run 3 lists the three options in a random order on every prompt and counts how often Qwen picks the first-listed one.
* **Open loop, parsed this time:** 5/24, 0/24, 3/24 and 2/24 correct after 1-4 turns, below the 6/24 you would get by guessing among the four reachable headings. One example: facing north, turn left, Qwen answers "Final: East", the mirror image of west.

Run 3 also adds `ring_noisy`, a ring whose bump gets 10% noise every turn, to check that the clip-and-normalise step holds the heading.

## Stages

**sensor.** Fit the compass plane by orthogonal Procrustes on 12 training objects × 8 directions × 4 wordings that contain a compass word ("The piano is to the east."). Choose the block on 6 validation objects. Test on 6 held-out objects with the same wordings and, separately, with wordings that contain **no compass word**: "The piano is toward the sunrise", "…in the direction of the pole star", "Face the gap between the sunset and the midday sun and you face the piano" (northern hemisphere). Strict scores use the training mean. Centred scores subtract a label-free mean of each template, taken over validation objects and all eight directions. The shuffled-label plane is the control. `circle.png` shows the held-out points in the plane.

**openloop.** "You are facing north. Then you turn left by 90 degrees. … Which compass direction are you facing now?" for 1–4 turns. Qwen answers in words; the ring answers by shifting its bump. "Qwen says start" counts replies that name the starting heading.

**ego.** One decision. Qwen in words is told its heading and the scene and asked: left, right or straight? The ring arm reads the scene sentence alone through the plane and uses the ring's heading. 6 held-out objects × 8 headings × 8 bearings × 2 wording families = 768 scenes. When the object is directly behind, either turn counts as correct, so chance is not one third. **Use the shuffled-label plane as the chance line.**

**episodes.** 32 walks to a target 4–7 units away. Each step the creature gets one sentence with the target's bearing (rounded to 8 directions; half the episodes use the no-compass-word wording) and takes one action: turn 45° left, turn 45° right, or step 1 unit. Arms:

| Arm | Bearing from | Heading from |
|---|---|---|
| oracle | true bearing | true heading |
| ring | Qwen's plane | the ring |
| ring_shuffled | shuffled-label plane | the ring |
| sensor_no_ring | Qwen's plane | none (treats the world bearing as egocentric) |
| text | Qwen in words | told to Qwen in words each step |

The text arm is told its true heading every step, which is generous. An unparsed reply wastes the step. Episode objects are the held-out test objects. `episodes.png` draws every path.

## What I expect, written before the first real run

* The plane reads compass words at 0.9 or better on held-out objects at some block in the late teens or low twenties, with all 8 neighbours in order.
* The no-compass-word family is the real test, because direct wording could be solved by a word lookup. I expect the four cardinal cues to work and the "gap between" diagonals to be weaker.
* In openloop, Qwen degrades with each added turn and often names the starting heading. The ring is exact by construction.
* In ego and episodes, the ring arm beats the text arm by a wide margin, and both controls collapse. sensor_no_ring only succeeds when the creature happens to face north, which shows the integrator is doing real work.

## What this does and does not show

The ring's rotation is engineered: it is exact by construction, so a ring win is a system result, not a discovery about Qwen. What is being measured is whether Qwen's own hidden geometry, read directly with no words parsed, is a good enough sensor to close the loop, including for sentences that contain no direction word. The write-back half (injecting the ring's heading into Qwen's compass plane) is in MotorCircuitLLM2. Centring uses validation-object means over a balanced set of directions, the same assumption as Brain IV's recalibration.

## Files

`ring.py` heading ring and phasor arithmetic · `world.py` scenes, wordings and walks · `sensor.py` the compass plane · `qwen.py` model, hidden states, replies · `loop.py` the stages · `plot.py` pictures · `test_loop.py` offline tests
