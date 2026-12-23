<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img src="banner-light.svg" alt="Jacobian Monologue" width="100%">
  </picture>
</p>

# Can a memory change what an AI decides?

In this experiment, it did. Wake one memory, and the chance that a small model picks the fix it points to goes from 9% to 65%.

<br>

<a href="#03-run-it"><img src="assets/readme/run-the-experiment.svg" alt="Run the experiment" height="64"></a>

<sub>v0.1.1 · Needs an NVIDIA GPU, Python 3.12 and uv. About 5 minutes to set up.</sub>

<br>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="schema-social-dark.svg">
    <img src="schema-social.svg" alt="Three facts line up, a memory wakes, and the model's decision flips from 9% to 65%. Change one relation and the memory stays asleep." width="680">
  </picture>
</p>

<br>

| Go to | When you want to |
|:---|:---|
| **[01 The story](#01-the-story)** | Get the story in one minute |
| **[02 Results](#02-results)** | See the numbers and the limits |
| **[03 Run it](#03-run-it)** | Run it yourself |
| **[04 The failed test](#04-the-failed-test)** | Read about the test that failed |
| **[05 Reference](#05-reference)** | Cite it, and check the license and patents |

<img src="assets/readme/section-1.svg" alt="Section 1 of 5" width="100%" height="80">

## 01 The story

A service breaks right after an update. The model must pick one: undo the update, clear a cache, or call for help.

**On its own, it undoes the update.** That's a sensible guess.

<br>

But a memory exists from last time: undoing the update didn't help. The real cause was old stored data.

**The memory wakes only when three facts line up:** the task, the symptom and the evidence all point at the same system.

<br>

| What happens | What the model picks |
|:---|:---|
| **The facts line up,** so the memory wakes | Clear the cache |
| **One link is changed,** so the memory stays asleep | Undo the update |

<br>

**The memory never says "cache".** The model has to work that out.

<img src="assets/readme/section-2.svg" alt="Section 2 of 5" width="100%" height="80">

## 02 Results

How strongly the model leans toward what the memory points to. Each number is its probability for that answer, read once, not a count of repeated tries.

| Scenario | Asleep | Awake | Result |
|:---|:---|:---|:---|
| **Payments** | 9% | **65%** | Flips |
| **Slow database** | 3% | **74%** | Flips |
| **Memory leak** | 22% | **82%** | Flips |
| **Sign-in errors** | 46% | 69% | Left out. The starting case wasn't fair |

<br>

**What it shows.** Facts arranged in OpenUSD can control whether a memory reaches a model, and that changes its choice.

**What it doesn't show.** The memory arrives as text the model reads. Nothing is written into the model itself.

<br>

These are results from one model, `Qwen/Qwen3.5-4B`. The full record is in [m7_robustness.json](results/m7_robustness.json) and [m7_aprime.json](results/m7_aprime.json).

<img src="assets/readme/section-3.svg" alt="Section 3 of 5" width="100%" height="80">

## 03 Run it

Get the code, then run these one at a time.

```bash
git clone https://github.com/JosephOIbrahim/jacobian-monologue.git
cd jacobian-monologue
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install "jlens @ git+https://github.com/anthropics/jacobian-lens"
uv pip install -e .
```

<br>

**Check the setup.** Turn on the environment first, with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux.

```bash
python scripts/verify.py
```

A line that says `SKIP` for the substrate is fine. Only the earlier test needs it.

<br>

**Run the main experiment**

```bash
python experiments/m7_usd_wake/run_aprime.py
```

Success ends with `VERDICT: USD CONFIGURATION CHANGES THE DECISION`.

<br>

<details>
<summary><strong>What it costs to run</strong></summary>

<br>

<!-- BENCH:COSTS:START -->
**What it costs - measured, not guessed:**

- **8.6 GB** peak VRAM
- **~5 min** first-time setup - torch is the big download
- **~5 s** model load from cache
- **0.47 s** headline run, start to verdict
- **~2 min** full robustness suite
- **19 µs** for the USD gate itself - ~12,000× cheaper than one model forward

Full numbers + the script: [`benchmarks/`](benchmarks/)
<!-- BENCH:COSTS:END -->

</details>

<br>

New to terminals? **[Use the step-by-step install](INSTALL.md)**

<img src="assets/readme/section-4.svg" alt="Section 4 of 5" width="100%" height="80">

## 04 The failed test

An earlier test asked if ranking the best memory first helps. **The answer was no.**

It went the other way. A memory did more the closer it sat to the question, whatever its rank.

The rule for stopping was set in advance, so the test stopped there and was reported. Its three planned controls were skipped. The most important one was run later, and is labelled that way.

<br>

**[Read the full writeup](WRITEUP.md)** or **[the plan and its deviations](BLUEPRINT.md)**.

<img src="assets/readme/section-5.svg" alt="Section 5 of 5" width="100%" height="80">

## 05 Reference

| Page | What it holds |
|:---|:---|
| **[Full guide](docs/guide.md)** | Everything, at three depths |
| **[Writeup](WRITEUP.md)** | The engineering detail |
| **[Install](INSTALL.md)** | Setup, with fixes for common errors |
| **[Benchmarks](benchmarks/README.md)** | Speed and memory use |

<br>

### Cite it

Use [CITATION.cff](CITATION.cff), or the "Cite this repository" button on GitHub.

### License and patents

The code is [Apache 2.0](LICENSE). Keep the [NOTICE](NOTICE) file with it, and please credit Joseph O. Ibrahim, "Jacobian Monologue", in public work.

**The main experiment is complete here.** The memory system used in the earlier, failed test isn't included. It is proprietary, with patents pending, and the license doesn't cover it.
