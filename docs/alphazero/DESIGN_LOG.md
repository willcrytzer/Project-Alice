# AlphaZero-style training environment: design log

**Purpose of this file.** This is the running record of how we're adapting Project Alice (an open-source Victoria 2 engine) into an AlphaZero-style neural-network training environment. It records the concepts, what the codebase survey found, the options we considered, and the decisions taken along with their reasons. It is written so the owner, or a new agent with no prior context, can pick the work up from here.

**How to maintain it.** Add decisions to the Decision Log (§6) with an ID, a date, a status (`DECIDED` / `PROPOSED` / `OPEN` / `SUPERSEDED`), and the reasoning. Don't delete superseded decisions: mark them and link to the decision that replaced them. Put measurements in §7 as they come in.

- Started: 2026-12-02
- Repo: `willcrytzer/Project-Alice`, a public fork of `schombert/Project-Alice` (upstream is very active, with commits most days)
- Upstream base at start: `a3006d9e8`

---

## 1. Goals and constraints (from the owner)

1. **AlphaZero-style training** of a neural-network agent that plays the game.
2. **Two run modes:**
   - **Visual:** the normal GUI is open and you can watch the NN-controlled agent play.
   - **Background:** an optimized, headless, parallel mode for generating training data.
3. **Everything lives in this repo** (C++ engine changes and the Python training code).
4. **Hardware-portable.** It must run on both machines:
   - Laptop: i7-13700H (14C/20T), 15.7 GB RAM, Intel Iris Xe integrated GPU, no CUDA.
   - Desktop: "meatier", with an AMD GPU (exact specs TBD, see Q11).
   - Therefore **no CUDA-only dependencies** anywhere in the stack.
5. **Repo hygiene:** protect `main` and require PRs on GitHub.
6. The owner knows neural networks well but is new to AlphaZero (see §2).

---

## 2. AlphaZero primer (for someone who knows NNs)

### 2.1 The core loop

AlphaZero has three parts: **one network, one search algorithm, and a self-play loop.**

**The network** `f_θ(s) → (p, v)` has two heads on a shared trunk:
- **Policy head `p`:** a probability distribution over the *legal* actions in state `s` (illegal actions are masked out before the softmax).
- **Value head `v`:** a scalar in [-1, 1], the predicted final outcome from `s` for the player to move.

**The search** is Monte Carlo Tree Search (MCTS) guided by the network. For each real decision, the agent runs `S` *simulations* from the current state. Each simulation:
1. **Select:** walk down the tree, at each node picking the action that maximizes
   `Q(s,a) + c_puct · P(s,a) · sqrt(Σ_b N(s,b)) / (1 + N(s,a))` (the "PUCT" rule).
   `Q` is the mean value seen through that action (exploitation). The second term favors actions the network's prior `P` likes that haven't been visited much yet (exploration).
2. **Expand + evaluate:** at a leaf, call the network once. Its `p` becomes the leaf's priors, and its `v` is the leaf's value estimate. **There are no random rollouts**: the value net replaces them, which was AlphaZero's key change over earlier MCTS.
3. **Backup:** add `v` to `W` and increment `N` along the path, so `Q = W / N`.

After `S` simulations, the **visit counts** `N(s,·)` at the root define an improved policy `π(a) ∝ N(s,a)^(1/τ)`, where `τ` is a temperature. The agent plays an action sampled from `π`. Dirichlet noise added to the root priors keeps exploration going during self-play.

**The self-play loop:**
1. Play games with the current network plus MCTS. For every decision, store the tuple `(s, π, z)`, where `z` is the eventual game outcome.
2. Train the network on recent tuples with
   `loss = (z − v)² − πᵀ log p + c·‖θ‖²`.
   This is **regression** for the value head plus **cross-entropy against soft targets** for the policy head. In NN terms it's ordinary supervised learning; only the labels come from search.
3. Repeat. The data distribution shifts as the network improves, so a replay buffer holds only recent games.

### 2.2 Why it works: search improves the policy

The search (MCTS) with the network is a stronger player than the network alone, because it looks ahead and corrects the prior using value estimates. Training `p` to imitate the search result `π` distills that improvement into the network. The better network then makes the next round of search stronger, and so on. The value head learns to predict outcomes under this ever-improving play. The literature calls this **policy iteration**, with MCTS as the improvement step. **Expert Iteration** (Anthony et al., 2017) is essentially the same idea, published concurrently.

### 2.3 What vanilla AlphaZero assumes, and how Alice compares

| AlphaZero assumes | Victoria 2 / Alice reality | Consequence |
|---|---|---|
| Two players, zero-sum | ~200 nations, general-sum, alliances | Start with **one learner nation** and treat the others (scripted AI) as the environment. Value = outcome for the learner only. Multi-agent self-play comes later. |
| One discrete move per turn | Simultaneous, continuous-time (daily ticks). A player can issue ~125 command types, each with large parameter spaces (move army X to any of ~2,700 provinces, …) | Need a **small, abstracted macro-action space** at a coarse cadence (e.g. monthly decisions), with the existing scripted AI executing low-level details. |
| Short games (~100s of moves) | 1836–1936 is ~36,500 daily ticks | Use **truncated episodes** (e.g. 5–10 game-year windows starting from saved snapshots) and **bootstrap** from the value net at the cutoff instead of a final `z`. |
| A cheap simulator that can be cloned | Ticks are not cheap (cost TBD, §7). The state is large. No in-memory snapshot API yet, though save/load serialization exists and is determinism-tested | **The biggest feasibility question.** Every MCTS simulation needs to restore a state and simulate forward. See §4. |
| Deterministic, perfect information | Deterministic given `game_seed` + commands (needed for multiplayer lockstep). Effectively perfect information | Good. It enables MCTS and exact replay of any training game in the GUI from `(seed, action log)`. |
| A clear win/loss | No win condition | We have to **define the objective** (Q1). |

### 2.4 Variants that matter here

- **Gumbel AlphaZero / Gumbel MuZero** (Danihelka et al., 2022): guarantees policy improvement with **very few simulations** (e.g. 2–16 instead of 800). This is the most relevant variant, because our simulator is expensive.
- **MuZero** (Schrittwieser et al., 2020): learns a *dynamics model* and runs MCTS in latent space, so search never touches the real simulator, which is used only for the actual steps. That removes the clone/simulate cost from search but adds a lot of complexity and needs more data.
- **Sampled MuZero:** for huge or continuous action spaces, it searches over a sampled subset of K actions.
- **Stochastic MuZero:** adds explicit chance nodes. Probably unnecessary, since Alice is seed-deterministic.
- **Precedent, AlphaStar (StarCraft II):** for a real-time strategy game with an enormous action space, DeepMind did **not** use MCTS. They used imitation learning from human games plus large-scale model-free RL (a "league" of agents). For Vic2-scale games, MCTS works only after heavy action abstraction.
- **Imitation bootstrap (AlphaGo, AlphaStar):** pre-train the policy on demonstrations before RL. **We have a free teacher: Alice's existing scripted AI** (`src/ai/`). Behavior cloning (BC) from it gives a sensible starting policy and tests the whole pipeline before any RL works.

---

## 3. Codebase survey findings (as of `a3006d9e8`)

### 3.1 Architecture overview

- C++20, built with CMake. The main target is `Alice`, and `AliceCommon` is an INTERFACE library holding flags and dependencies. The Windows build uses MSVC and clang-cl toolchains (`CMakePresets.json`); CI uses VS 2026 ("Visual Studio 18 2026") and Linux clang-23. It links LLVM-C (JIT for scripted triggers/effects), TBB (parallelism within a tick), GLFW/GLEW (GUI), and LuaJIT.
- **Game state** is `sys::state` ([src/gamestate/system_state.hpp](../../src/gamestate/system_state.hpp)). The bulk is `state.world`, a generated **DataContainer** (`dcon`, schema at [src/gamestate/dcon_generated.txt](../../src/gamestate/dcon_generated.txt)). It's struct-of-arrays and ECS-like, with entities such as `nation`, `province`, `pop`, `army`, `regiment`, and `war`. It's SIMD-friendly via the `ve::` vector types, which is good for building observation tensors cheaply.
- **Running the game** requires a Victoria 2 install for assets. Alice.exe sits next to `v2game.exe`. The owner has Vic2 via Steam at `C:\Program Files (x86)\Steam\steamapps\common\Victoria 2`.

### 3.2 The simulation loop

- `sys::state::single_game_tick()` ([system_state.cpp ~L4937](../../src/gamestate/system_state.cpp#L4937)) advances **one day**. It runs pops, economy, military, diplomacy, events, and the **scripted AI**, which is called directly inside the tick (≈50 `ai::` calls at ~L5250–5490 on daily, monthly, and staggered schedules).
- `sys::state::game_loop()` (~L5700) wraps the tick with real-time pacing (speed 1–4 = 2000/750/250/125 ms per day, speed 5+ = uncapped), pause handling, and networking.
- The scripted AI skips nations where `is_player_controlled` is true. That flag is the natural hook for handing a nation to the NN.

### 3.3 Existing headless mode

- `-headless` already exists in both entry points (`src/entry_point_win.cpp`, `src/entry_point_nix.cpp`). It runs the game loop with no window, gives every nation to the AI, and supports `-speed N` and `-repeat` (reload the scenario when a game ends).
- [src/headless_run.hpp](../../src/headless_run.hpp) (upstream PR #2320) adds batch flags **only in the Linux entry point**: `-years N`, `-seed N`, `-threads N` ("1 makes runs reproducible"), and `-dump DIR` (monthly CSVs of nation stats, prices, and province ownership). **The Windows entry point does not wire these up.** That's an easy, early gap to close.

### 3.4 Action interface: the command system

- [src/gamestate/commands.hpp](../../src/gamestate/commands.hpp) defines about **125 gameplay command types** (research, national focus, budget, construction, diplomacy, war and peace, army and navy movement, reforms, events, …). Each has a `can_X(state, nation, …)` legality check and an `execute_X` function. That gives us **action masking** for free.
- Commands are how human players and multiplayer clients act, so an agent that acts *only* through commands plays by the same rules as a human. (Proposed principle, see D-P1.)
- The scripted AI itself is mixed: ~78 `command::` calls and ~180 direct state mutations in `src/ai/`.

### 3.5 Snapshot and restore (needed by MCTS)

- No in-memory clone API exists. However, `write_save_section` / `read_save_section` ([serialization.hpp](../../src/gamestate/serialization.hpp)) followed by `fill_unsaved_data()` round-trips the full game state, and that path is **determinism-tested**. [tests/determinism_tests.cpp](../../tests/determinism_tests.cpp) has `sim_game_with_saveload_*` tests: save, reload into two states, tick both, and compare. So snapshot = serialize to a memory buffer, and restore = deserialize + `fill_unsaved_data()`. **The cost is unknown and must be measured** (§7). `fill_unsaved_data` recomputes derived data and may dominate.
- The tests also show that **two `sys::state` objects can coexist in one process** when ticked sequentially (they're heap-allocated, "too big for the stack").

### 3.6 Concurrency limitation

- Simulation code has **~156 function-level `static` locals** (e.g. `static demographics::ideology_buffer` inside `single_game_tick`, plus many `static ve::vectorizable_buffer` objects in `demographics.cpp`) and **13 `thread_local`s**. **Two game states cannot tick concurrently in one process.** Upstream is slowly removing these (e.g. commit `9297d9a28`, "replace thread_local variable with dcon buffer").
- **Consequence:** parallelism for self-play = **multiple OS processes**, each with one game state, plus TBB threads inside each tick. Tuning processes × threads per machine is a measurement task.

### 3.7 Environment and tooling on the laptop (2026-12-02)

- No CMake, Visual Studio, clang-cl, or Python on PATH. **The toolchain must be installed before anything else.**
- GitHub: the `gh` CLI is authenticated as `willcrytzer`. The fork is public, Actions are enabled, **no branch protection or rulesets** exist, and no Actions runs exist yet on the fork.
- CI ([.github/workflows/build.yml](../../.github/workflows/build.yml)) builds on every push and PR (Linux Debug + Windows Debug + Incremental). An aggregate job named **`Build Matrix`** is the natural required status check.

---

## 4. The central feasibility question: is search over the real simulator affordable?

AlphaZero's cost per real decision is roughly:

```
cost_per_decision ≈ S × ( C_restore + D × T_tick + T_nn )
  S         = MCTS simulations per decision
  C_restore = time to restore a snapshot (deserialize + fill_unsaved_data)
  D         = game days between decisions (e.g. 30 for monthly)
  T_tick    = wall time per daily tick
  T_nn      = one network evaluation (negligible for small nets on CPU)
```

**Illustrative only (real numbers are TBD in §7):** with `T_tick = 20 ms`, `D = 30`, `C_restore = 50 ms`, and `S = 16`, a decision costs ≈ 16 × 0.65 s ≈ **10 s**. A 10-year episode has 120 monthly decisions, so ≈ **20 min per episode per worker**. With ~6 workers on the laptop (RAM-limited), that's ~18 episodes/hour. That is workable for *small* action spaces and small nets with few simulations (Gumbel). It is hopeless for classic 800-simulation AlphaZero.

Memory: keeping a snapshot at every tree node costs `S × snapshot_size` per decision. The alternative is to re-simulate from the root by replaying the action path (deterministic), which trades CPU for RAM.

**Three candidate algorithm paths** (decision Q6, gated on the measurements):

| Path | What | Pros | Cons |
|---|---|---|---|
| **A. Gumbel AlphaZero over the real sim** | MCTS with S≈4–16 simulations. Each simulation restores a snapshot and simulates one macro-step. | Faithful to AlphaZero. Exact model, so no model errors. | Expensive per decision. Works only if `T_tick` and `C_restore` are small enough. |
| **B. BC, then model-free RL (PPO), then add search later** | Clone the scripted AI, then improve with policy gradients, with no search during training. | Cheapest per sample. Proven for RTS-scale games (AlphaStar). | Not "AlphaZero". Sample-hungry. |
| **C. MuZero-style** | Learn a latent dynamics model and search in it. | Search cost independent of the simulator. | Most complex. Needs lots of data. Hard to debug. |

**Current recommendation:** build the environment so that Path A is *possible* (snapshot/restore, legal-action masks, deterministic replay), start with **behavior cloning from the scripted AI** (it validates every pipeline component without any RL working yet), then run **Gumbel AlphaZero with few simulations** on a deliberately tiny decision domain. Escalate to B or C only if the measurements make A infeasible.

---

## 5. Proposed system architecture (PROPOSED, not yet decided)

```
                         ┌───────────────────────────────────────────┐
                         │  Python learner (ml/)                     │
                         │  PyTorch: CPU everywhere; AMD GPU via     │
                         │  ROCm / DirectML where available          │
                         │  replay buffer ← trajectory files         │
                         │  train → export model_NNNN.onnx           │
                         └──────────────▲──────────────┬─────────────┘
                     trajectories       │              │  ONNX checkpoints
                     (s, π, z, mask)    │              ▼  (watched dir, hot-reload)
 ┌──────────────────────────────────────┴──────────────────────────────────┐
 │  N × Alice.exe -selfplay  (headless, one game state per process,        │
 │  -threads k, C++ MCTS, ONNX Runtime CPU inference)                      │
 └─────────────────────────────────────────────────────────────────────────┘
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  Alice.exe (normal GUI) -nn_nation TAG -model path.onnx                 │
 │  same agent code; watch it play live at any game speed, or              │
 │  replay any training game from its (seed, action log)                   │
 └─────────────────────────────────────────────────────────────────────────┘
```

Key ideas:
- **The C++ side owns the game loop and MCTS. Python owns only training.** The game exe already handles headless and GUI modes, so the agent code lives in the engine and both modes use it. That avoids wrapping a GUI-entangled, LLVM-linked engine as a Python extension module (pybind11), which would be possible but painful.
- **ONNX as the model interchange format.** PyTorch exports ONNX. The engine runs inference with **ONNX Runtime**, which provides a CPU execution provider everywhere and a **DirectML** execution provider on Windows for both Intel iGPUs and AMD GPUs. That satisfies the portability constraint. For small nets at batch size ≈1 (MCTS leaves), CPU inference will probably *beat* the GPU anyway.
- **Training device is a config value:** `cpu` by default. On the AMD desktop, use ROCm (Linux/WSL2, or AMD's PyTorch-on-Windows ROCm builds if the card is supported; verify) or `torch-directml`. No CUDA-only code.
- **Process-level parallelism** (§3.6).
- **Recording `(seed, start snapshot, action log)`** per game enables exact replay in the GUI. That needs the determinism checks in Q12.

Proposed code layout (Q9):
- `src/ml/`: C++ environment API (observe, legal actions, apply action, snapshot/restore), observation encoder, action decoder, MCTS, ONNX inference wrapper, and self-play runner. Compiled behind a CMake option, e.g. `ALICE_ML=ON`, so upstream builds are unaffected.
- `ml/`: the Python package (training, replay buffer, export, configs, launch scripts for N workers).
- `docs/alphazero/`: this log plus any further design notes.
- **Minimal hooks in upstream files** (entry points for CLI flags, a skip-check in the AI dispatch, a hook in the tick), so merging upstream stays easy.

---

## 6. Decision log

### Decided

**D1. All work lives in this repo.** `DECIDED` 2026-12-02 (owner requirement).
Engine changes and the Python training code both live in `willcrytzer/Project-Alice`.

**D2. Two run modes are required: visual (GUI) and optimized background (headless).** `DECIDED` 2026-12-02 (owner requirement).
Consequence: the agent must live in code shared by both modes, i.e. inside the engine (see §5).

**D3. Hardware-portable: runs on the laptop (Intel iGPU) and the desktop (AMD GPU); no CUDA dependency.** `DECIDED` 2026-12-02 (owner requirement).
Consequences: ONNX Runtime (CPU / DirectML) for inference; CPU-viable model sizes; the training device is configurable.
Clarification (2026-12-02): "no CUDA dependency" means **no NVIDIA-only components** (custom CUDA kernels, TensorRT, ORT's CUDA EP, NVIDIA-only libraries). AMD's equivalent of CUDA is **ROCm**, with HIP as the CUDA-like language and MIOpen as the cuDNN-like library. PyTorch's ROCm builds reuse the `torch.cuda` API, so `device="cuda"` runs on a supported AMD GPU unchanged. Plain PyTorch training code is therefore portable as-is: `cuda` covers NVIDIA and ROCm, and `cpu` is the fallback (the Intel laptop). ROCm support depends on the exact card and OS. Linux is first-class, while Windows native and WSL2 support is narrower (mostly RDNA3/RDNA4). Check the AMD GPU model against ROCm's support matrix (Q11).

**D4. Protect `main` on GitHub and require PRs.** `DECIDED` 2026-12-02 (owner requirement). Implemented in D10.

**D5. Reward = Option A from §10 (pairwise ratio margins, softmin across the 3 score components, weighted average over rivals, delivered as a potential-based per-step reward).** `DECIDED` 2026-12-02.
Why: it's bounded in [-1, 1] (fits the value head), rewards large margins, pushing rivals down raises it directly, it's scale-free across components, and one knob (τ) sets how strict the balance is.

**D6. The rival set and weighting are configurable, not fixed.** `DECIDED` 2026-12-02.
The implementation must support at least these modes:
- `max`: only the strongest rival;
- `top_k_equal`: top-k by total score, excluding self, equal weights (k configurable, default 8);
- `top_k_softmax`: top-k with weights ∝ exp(total_score / T);
- `all_civilized_equal`: every civilized independent nation;
- an explicit tag list;
- `rank_window`: the k nations closest to the learner in total-score rank, excluding self. For a GP this is roughly the top 8; for a minor it is its realistic peer group. **Default rival mode** (owner confirmed 2026-12-02), with k = 8 by default. Other modes remain selectable by config.

R is recomputed each time Φ is evaluated. τ, ε, k, and T are config values as well. The chosen config must be recorded with every training run.

The own-growth term (option G) is settled by D7; see §10.9.

**D7. Own-growth term: implement now, log always, phase in with the action space.** `DECIDED` 2026-12-02 (owner accepted the §10.9 recommendation and set α = 0.75).
```
Φ_total = α · Φ_rel + (1 − α) · Φ_abs        (§10.9 defines Φ_abs)
```
- Implement `Φ_abs` and α as config now.
- **Always log** Φ_rel, Φ_abs, the learner's balanced strength B(L), and each raw component (P, I, M). Raise an alarm when Φ_rel rises while B(L) falls (the scorched-earth signature).
- **α = 1.0** (purely relative) while the NN's action space is purely economic or domestic (no war, embargo, or diplomatic-aggression actions).
- **α = 0.75** once any war, embargo, or diplomatic-aggression action enters the action space.
- Interpretation note: the owner said "go with your recommendation, alpha = 0.75". That was read as 0.75 replacing the ≈0.8 recommended for the war/diplomacy phase, not as 0.75 from day one. Confirm with the owner if this is ever in doubt; if wrong, set α = 0.75 for all phases.
- B_ref default: the scripted-AI-only baseline for the same nation on the same date (§10.6 #4). Fallback: the learner's own B at the episode start until the baseline table exists.

**D8. One generalist policy for any nation (Q2).** `DECIDED` 2026-12-02.
One network controls whichever nation it is assigned. The owner noted that political options differ per nation and accepted that.
- **Observations are ego-centric:** features are framed from the controlled nation's perspective ("me / my neighbors / my rivals sorted by threat or score"), plus descriptive context features (size, civilized status, government type, GP status, …). **No per-tag one-hot or embedding by default.** It lets the network memorize nation-specific tricks but hurts generalization to rare or unseen nations. It may be added later as an optional input.
- **The action vocabulary is universal, with legality masks.** Decisions, reforms (civilized and uncivilized), event choices, etc. are finite enumerable sets in the loaded mod. The policy head covers the union, and `command::can_X` masks what this nation can't do. Phase-1 budget/tax actions are identical for all nations, so per-nation differences matter only once political actions are added. A later option is to replace fixed indices with candidate-scoring heads (embed each action's features), which generalize across mods.
- **Rare actions** (e.g. forming Germany) get a weak training signal. Search evaluates actions by value, which helps, but Gumbel search with few simulations only evaluates the top-k sampled candidates. Consider a prior floor or forced root exploration for rarely available actions.
- **Nation sampling:** stratify by category (GP, secondary power, civilized minor, uncivilized) rather than uniformly over ~200 tags. Curriculum: start with ~8 diverse nations, then widen.
- **Held-out evaluation nations:** never trained on; used to measure generalization.
- **Multiple learners per game (later):** because the policy is shared, one game can host several learner nations, multiplying data per simulated tick. Simulation is the scarce resource, so this is a big efficiency lever. Complication: each learner's MCTS needs a model of the other learners during search. Default answer: they follow the network's prior policy without search.
- **Reward interplay:** Option A is scale-free and delta-based, and D7's B_ref is a same-nation baseline, so rewards are comparable across nations of very different strength. For the rival set, see the `rank_window` mode added to D6.

**D9. The first NN-owned domain is budget and tax, chosen as presets (Q3).** `DECIDED` 2026-12-02.
- **Action:** each decision, the NN picks one of a small set (~6–10) of named budget presets, applied through `command::change_budget` (the 16 sliders in `command::budget_settings_data`, [commands.hpp ~L292](../../src/gamestate/commands.hpp#L292): education, military, admin, social, land, naval, construction, and stockpile spending; poor, middle, and rich tax; import and export tariffs; domestic investment; overseas; subsidies).
- **Cadence:** monthly (Q4). This matches the scripted AI, which runs `ai::update_budget` on day 19 of every month (`system_state.cpp` ~L5356). For the learner nation in NN mode, the scripted `ai::update_budget` must be skipped (D-P4 mask).
- **Presets must be relative to per-nation legal ranges.** Allowed min and max for taxes, tariffs, and spending differ by nation (government type, ruling party, …; `economy::budget_minimums` / `budget_maximums`, enforced by `economy::bound_budget_settings`, `economy.cpp` ~L6620). So presets are defined as **fractions of [min, max]**, not absolute values. That is required for the generalist policy (D8).
- **Preset design (`PROPOSED`):** derive most presets by logging the scripted AI's budget settings across many nations, dates, and seeds (normalized to [min, max]), then clustering them (e.g. k-means, k ≈ 6–8). Add 2–3 hand-designed extremes (max revenue, austerity, military buildup) so the NN can explore beyond what the scripted AI does. The same logs give behavior-cloning data (nearest preset = label).
- **Later refinement:** factor the preset into independent heads (tax level × spending emphasis × tariff stance).
- **Possible upstream bug noticed (not fixed):** in `bound_budget_settings`, middle tax is clamped with `maximums.rich_tax` instead of `maximums.middle_tax` (`economy.cpp` ~L6639). Verify before relying on middle-tax bounds; it's a candidate upstream PR.

**D10. GitHub repo governance (Q10).** `DECIDED` and **APPLIED** 2026-12-02.
- **Ruleset `protect-main`** (id 28630239) on the default branch, applied via `gh api`:
  - PR required, with **1 approving review**, stale approvals dismissed on push, and the most recent push must be approved by someone other than its pusher;
  - required status check **`Build Matrix`** (the aggregate job of `.github/workflows/build.yml`: Linux clang Debug + Windows VS 2026 Debug builds; upstream runs take ~7–10 min);
  - **no force pushes**, **no deletion** of `main`.
- **Bypass:** the Repository Admin role (only the owner), in `pull_request` mode. Direct pushes are blocked for everyone. The owner can merge their *own* PRs (which GitHub won't let them approve) via "bypass rules" on the PR page.
- **Approval model: option A (bot account).** Claude works through a separate machine account (**`wfc-bot`**, user id 364251183, write collaborator; invited 2026-12-02). Claude pushes branches and opens PRs as the bot. The owner reviews, approves, and merges. The bot can't approve or merge its own PRs. Status: bot created and invited 2026-12-02. Claude Code picks up the bot token via `GH_TOKEN` in `.claude/settings.local.json`, which is ignored locally via `.git/info/exclude` and never committed. Commits are authored as `wfc-bot <364251183+wfc-bot@users.noreply.github.com>`.
- **Interaction limit `collaborators_only`**, which blocks non-collaborators from commenting, opening issues or PRs, and reacting. **It expires 2027-06-03T03:08Z and must be renewed:**
  `gh api -X PUT repos/willcrytzer/Project-Alice/interaction-limits -f limit=collaborators_only -f expiry=six_months`
- **Issues enabled** for the owner's own use (protected by the interaction limit). Wiki and Projects were left at their defaults (wiki editing defaults to collaborators only).
- **Rejected: making the repo private.** A fork of a public repo can't be private, and on GitHub Free rulesets/branch protection don't apply to private repos (Pro needed).
- **Upstream sync:** via PR from a `sync/upstream-YYYYMMDD` branch, so upstream merges also pass `Build Matrix`.

### Proposed principles (recommended, awaiting owner confirmation)

**D-P1. The agent acts only through the command API** (`command::can_X` / `execute_X`), never by mutating state directly.
Why: it gives legality masks for free, guarantees the agent can't "cheat" beyond what a human player can do, and makes action logs replayable and multiplayer-compatible.

**D-P2. Keep ML code isolated from upstream code** (`src/ml/`, `ml/`, a CMake option, minimal hooks).
Why: upstream changes daily, and isolation keeps merges cheap.

**D-P3. Start with one learner nation in a single-agent framing.** Every other nation stays on the scripted AI.
Why: it removes the multi-agent and general-sum complexity at first. Self-play across nations comes later.

**D-P4. Use a hybrid controller in phase 1: the NN owns specific decision categories, and the scripted AI keeps the rest for that nation.**
Why: handing the NN everything (army micro, etc.) at once is intractable. Implementation idea: a per-nation bitmask of "NN-owned AI subsystems" checked in the `ai::` dispatch, instead of overloading `is_player_controlled`.

Why not let the NN control the whole nation from the start (discussed 2026-12-02):
1. **Combinatorial action space:** per day, ~20 armies × ~2,700 provinces, plus construction, 16 budget sliders, diplomacy toward ~200 nations, and more. Go has ~250 moves per turn. Search with few simulations covers essentially none of it.
2. **Credit assignment:** thousands of decisions per month against one score-delta reward.
3. **Data budget:** our simulator gives maybe tens of games per hour. For comparison, AlphaZero used millions of games, OpenAI Five ~180 game-years per day on ~100k cores, and AlphaStar up to 200 game-years per agent plus human replays.
4. **Cold start:** an untrained NN running everything collapses the nation, so training data comes from degenerate games. The hybrid keeps positions realistic.
5. **Debuggability:** with one NN-owned domain at a time, failures are attributable.

**Widening path:** budget/tax, then all economic decisions, then research/focus/reforms/political decisions, then diplomacy and war declarations (α → 0.75 per D7), then **strategic military** (the NN picks fronts, targets, and peace; the scripted AI does pathfinding and unit movement), then possibly operational military. Unit micro is expected to stay scripted on this hardware. Widen only when the previous layer beats the scripted-AI baseline.

**D-P5. Measure before choosing the algorithm** (§4, §7).

**D-P6. Bootstrap with behavior cloning from the scripted AI** before any RL.

### Open questions (owner input needed)

**Q1. What is the objective (reward)?** Vic2 has no win condition. Owner direction (2026-12-02): reward a **balance** of the three score components (prestige, industrial, military) so the agent can't specialize in one, and make it **relative**, rewarding a large margin over other nations (pushing them down counts). The detailed brainstorm is in **§10**. Earlier candidates:
- (a) The game's own GP score (prestige + industrial + military) or its rank at the end of the window.
- (b) **The change in score rank or relative score versus rivals over the window.** *Recommended:* it's naturally bounded and comparative, which fits AlphaZero's value in [-1, 1].
- (c) Something narrower that matches the first action domain (e.g. GDP or industrial score if the NN controls the economy).
- (d) Survival or territory.

**Q2. Which nation(s)?** `DECIDED`: any nation, with one generalist policy (D8). Still open: the initial curriculum nation list and the held-out evaluation list.

**Q3. Which decision domain comes first ("hello world")?** `DECIDED`: budget/tax presets, monthly (D9). Original candidates, smallest first:
- Research choice (small action space, but slow and weak signal).
- National focus.
- Budget and tax presets (fast, strong economic signal). *Recommended* as the first domain.
- Factory and construction priorities.
- War declarations (high leverage, sparse).

The aim is to get the *whole pipeline* (environment → network → MCTS → training → GUI watching) working end to end on a tiny domain, then widen it.

**Q4. Decision cadence?** `DECIDED` for the budget domain: monthly (D9). Revisit for each new domain.

**Q5. Episode design?** *Recommended:* 5–10-year windows starting from a pool of snapshots at varied dates, with value bootstrapping at truncation. The determinism tests already generate 10-year checkpoint saves (`populate_test_saves`), which we can reuse.

**Q6. Algorithm path: A, B, or C** (§4)? Decide after the §7 measurements. Current lean: BC, then Gumbel AlphaZero (A).

**Q7. Runtime stack?** *Recommended:* PyTorch for training, ONNX for export, ONNX Runtime (CPU EP default, DirectML EP optional) for inference in C++.

**Q8. Process topology?** *Recommended:* C++ actors write trajectory files, and a Python learner reads them and writes ONNX checkpoints that actors hot-reload. The alternative is Python driving the simulation through pybind11, which is harder with this build.

**Q9. Code layout and CMake option?** See §5. Name of the option and folders?

**Q10. GitHub protection settings.** `DECIDED` and applied; see D10. Original proposal, kept for context:
- Require a pull request before merging with **0 required approvals** (a solo owner can't approve their own PR on GitHub).
- Require the `Build Matrix` status check? Note: CI builds Windows and Linux on every push, which may be slow. Options are required, or optional at first.
- Block force-pushes and block deletion.
- Bypass: none, *or* repository-admin bypass. Note that GitHub's "Sync fork" button pushes directly to `main` and would be blocked without a bypass.
- *Recommended:* no bypass. Sync upstream through PRs from a `sync/upstream-YYYYMMDD` branch, which also puts every upstream merge through CI.

**Q11. Desktop specs?** Which AMD GPU model, CPU, and RAM? Linux/WSL2 or Windows? This decides whether ROCm is usable for training and how many self-play workers to run.

**Q12. Which determinism guarantees do we need?** The Linux headless code says "`-threads 1` makes runs reproducible", which implies runs with multiple TBB threads may not be bit-reproducible, even though multiplayer lockstep depends on determinism. To verify: is a run reproducible with threads > 1? Exact replay in the GUI needs it, and MCTS benefits from it.

---

## 7. Measurements (to be filled in)

Run on both machines. These numbers decide Q6 and worker counts.

| Metric | Laptop | Desktop | Notes |
|---|---|---|---|
| `T_tick` (ms per daily tick), early game (1836) | | | `-headless -years N` prints seconds per year |
| `T_tick`, late game (1900+) | | | pop and war counts grow |
| Peak RAM per Alice process (headless) | | | caps the worker count |
| Snapshot size (save section, uncompressed) | | | |
| Snapshot write time | | | |
| Restore time (read + `fill_unsaved_data`) | | | likely dominant |
| Throughput: processes × threads sweep | | | game-days per second, total |
| Reproducible with threads > 1? | | | Q12 |

---

## 8. Roadmap / next steps (proposed order)

0. **GitHub setup (Q10).** Create the `main` ruleset. Branch from here on.
1. **Toolchain.** Install VS 2026 Build Tools with clang-cl/LLVM, plus CMake (and Ninja), on the machine(s) used for building. Build `Alice` in release mode. Run it against the Vic2 install, and build or load a scenario.
2. **Close the Windows headless gap.** Wire `-years`, `-seed`, `-threads`, and `-dump` (from `headless_run.hpp`) into `entry_point_win.cpp`. This is also a good upstream PR candidate.
3. **Measure (§7).** Add a small snapshot/restore benchmark built from the determinism-test code path.
   - Also build the **scripted-AI baseline table** (per nation, per date, over several seeds) from `-headless -dump` runs. D7 uses it as `B_ref`, and the evaluation harness uses it as the comparison baseline.
4. **Decide Q1–Q6** using the numbers.
5. **Environment API skeleton** (`src/ml/`): `observe()`, `legal_actions()`, `apply(action)`, `snapshot()`, `restore()`, plus an NN-controlled-subsystem mask on nations (D-P4).
6. **Logging the scripted AI as a teacher.** Record `(observation, scripted AI's choice)` for the chosen domain, then train a BC policy in Python.
7. **ONNX inference in the engine.** Load the BC model and let it control the domain for the learner nation, in both headless and GUI modes (the first "watch it play" milestone).
8. **MCTS (Gumbel) plus a self-play actor**, the trajectory format, the Python learner, the checkpoint hot-reload, and a multi-process launcher.
9. **Evaluation harness.** Compare the NN agent against the scripted AI across fixed seeds. Track Elo or mean score delta.
10. **Widen:** more domains, more nations, multi-agent self-play.

---

## 9. Glossary

- **PUCT:** the MCTS selection rule that combines value (`Q`) with prior-weighted exploration.
- **Visit-count policy `π`:** the improved policy MCTS produces, and the policy head's training target.
- **Gumbel AlphaZero:** an AlphaZero variant whose policy improvement holds with very few simulations.
- **BC (behavior cloning):** supervised imitation of a teacher's actions.
- **Truncated episode / bootstrapping:** ending an episode early and using `v(s_end)` as the stand-in for the outcome after the cutoff.
- **dcon:** Alice's generated struct-of-arrays data container (`state.world`).
- **EP (execution provider):** ONNX Runtime's backend (CPU, DirectML, ROCm, …).
- **Scripted AI:** Alice's hand-written AI in `src/ai/`.

---

## 10. Reward design (Q1), 2026-12-02. Option A `DECIDED` (D5, D6); own-growth term `DECIDED` (D7)

### 10.1 Facts from the code

- Score = `military_score + industrial_score + prestige_score`, a **raw, unweighted sum** (`nations::update_rankings`, [src/nations/nations.cpp ~L960](../../src/nations/nations.cpp#L960)). The components have very different scales, so the largest one dominates the total. That's why "maximize total score" invites specialization.
- `industrial_score`: 4 × factory level × employment, summed over factories, plus foreign investment as a GP (`update_industrial_scores`, ~L904). **It's stored as `uint16`, so it saturates at 65,535.** Check whether any nation gets near that.
- `military_score`: based on regiments, unit quality, capital ships, and +1 per leader or regiment (~L929). It can be inflated by spamming units, at an economic cost.
- `prestige_score`: `max(0, prestige + permanent_prestige)` (~L955).
- **Rank is not purely score.** Nations with no provinces, then uncivilized nations, then subjects always rank below the rest regardless of score. Mods can replace ranking through a Lua function (`init_rankings_lua`). Any rank-based reward inherits these rules.

### 10.2 Notation

- `s_k(n)`: component `k ∈ {P, I, M}` of nation `n`. `L` is the learner and `R` is the **rival set** (see 10.4).
- Every option below produces a **position value `Φ(L) ∈ [-1, 1]`** ("how dominant am I right now"). §10.5 covers how `Φ` becomes a training signal.
- **Balance operator:** an aggregator over the three components that rewards the weakest one more than an average would.
- **Useful identity:** `(a − b)/(a + b) = tanh(½·ln(a/b))`. This "ratio margin" is bounded in [-1, 1], scale-free (it doesn't care whether the units are 100s or 10,000s), and symmetric. It's 0 when equal, ≈ 0.33 at 2×, and ≈ 0.82 at 10×.

### 10.3 Options

**A. Pairwise margin with a soft-min over components** *(recommended)*
```
d_k(L,r) = (s_k(L) − s_k(r)) / (s_k(L) + s_k(r) + ε)        ∈ [-1,1], per component, per rival
D(L,r)   = softmin_τ( d_P, d_I, d_M )                        balance: you must beat r on all three
Φ(L)     = Σ_r w_r · D(L,r)                                  weighted over rivals, Σ w_r = 1
softmin_τ(x) = −τ · ln( mean_k exp(−x_k / τ) )               τ→0: min;  τ→∞: mean
```
- **Pros:** bounded, so it fits the AlphaZero value head directly. **Margin-sensitive** ("a big diff" pays more than barely winning). Lowering a rival's score raises `Φ` directly. Scale-free, so no normalizers are needed. One knob (`τ`) moves from strict balance (min) to lenient (mean).
- **Cons:** the ratio margin saturates, so going from 10× to 20× pays little. That's arguably good, since it stops the agent from over-investing in one rival. Small denominators are noisy when a component is near 0 (prestige can be 0), so use `ε`.
- **Worked example.** Learner (P, I, M) = (100, 400, 200) and rival = (150, 300, 250). Then d = (−0.20, +0.14, −0.11). The arithmetic mean = −0.06, and the min = −0.20. Softmin with τ=0.1 gives **−0.13**: winning on industry doesn't hide losing on prestige and military.

**B. Normalize, balance, then subtract the best rival**
```
x_k(n) = s_k(n) / max_j s_k(j)                  ∈ [0,1]   (or / mean of top-8, see 10.6)
B(n)   = M_p( x_P, x_I, x_M )                    power mean: p=1 mean, p=0 geometric, p→−∞ min
Φ(L)   = B(L) − max_{r∈R} B(r)                   ∈ [-1,1]
```
- **Pros:** simple and intuitive ("my balanced strength minus the best rival's"). `p` is the balance knob. The geometric mean (p=0) is the classic "can't neglect anything" aggregator, since any component at 0 sends B to 0.
- **Cons:** `max` means only the #1 rival matters. Dragging down #2–#8 earns nothing until one of them becomes #1. It's also sensitive to the leader in each component through the normalizer.

**C. World share (inherently zero-sum)**
```
share_k(n) = s_k(n) / Σ_j s_k(j)
Φ(L) = tanh( c · ln( G(share(L)) / G_top8 ) )    G = geometric mean over k; G_top8 = mean of G over top-8 rivals
```
- **Pros:** zero-sum by construction, since any gain for you is a loss in share for everyone else. Robust to score inflation over the century (scores grow as industry grows).
- **Cons:** shares are small numbers and need the tanh/log rescaling. Hurting a minor nation moves the denominator as much as hurting a rival of the same size, which doesn't target your competitors.

**D. Mean minus an imbalance penalty**
```
x_k = normalized component (any normalizer in 10.6), relative to rivals: x_k = d_k averaged over R
Φ(L) = clip( mean_k x_k − λ · std_k x_k , −1, 1 )      (or − λ·(max_k − min_k))
```
- **Pros:** most explicit, since "imbalance costs λ per unit" is easy to explain and tune.
- **Cons:** two terms to tune. The clipping loses information at the extremes.

**E. Weakest link with a tie-breaker**
```
Φ(L) = min_k x_k + ε_tb · mean_k x_k        (x_k relative to rivals, e.g. mean over R of d_k)
```
- **Pros:** the strictest balance, because only improving your worst component pays (plus a little for the rest).
- **Cons:** the signal plateaus. Work on a non-weakest component looks worthless until it becomes the weakest, which makes credit assignment slow. Option A with a small τ approximates this more smoothly.

**F. Ordinal (per-component rank)**
```
q_k(L) = 1 − 2·(rank_k(L) − 1)/(N − 1)      ∈ [-1,1], rank among civilized independent nations
Φ(L)   = softmin_τ(q_P, q_I, q_M)
```
- **Pros:** immune to scale and outliers. Very stable.
- **Cons:** **ignores margin.** Being 1% ahead equals being 10× ahead, which goes against the "big diff" requirement. Better as a secondary or evaluation metric than as the reward.

**G. Hybrid: own growth plus relative dominance**
```
Φ(L) = α · Φ_relative(L) + (1 − α) · Φ_absolute(L)      e.g. α = 0.7
```
- A purely relative reward is happy if *everyone*, including you, gets poorer, as long as the others lose more (scorched-earth wars, mutual ruin). An absolute-growth term (e.g. balanced own growth, `tanh(ln(B_end/B_start))`) penalizes that. Use it if scorched-earth behavior shows up.

### 10.4 Choosing the rival set R and weights w_r

| Choice | Effect |
|---|---|
| `max` (only the #1 rival) | Harshest; only beating the leader counts. Sparse signal while far behind. |
| **Top-k by total score, excluding self (k = `great_nations_count`, i.e. 8)** | *Recommended.* Your actual competitors. Pushing any GP down pays. Recompute R at each evaluation. |
| Top-k with `w_r ∝ softmax(score_r / T)` | Like top-k, but stronger rivals count more. |
| Neighbors and current enemies | Encourages local dominance. Possibly too narrow. |
| All civilized nations, equal weight | Crushing a minor counts like beating Britain. Not recommended. |

### 10.5 Turning Φ into the training signal

- **Terminal:** `z = Φ(end of episode)`. Simplest, but the start position dominates in short episodes (starting as Britain ≠ starting as Sardinia).
- **Delta over the window:** `z = Φ(end) − Φ(start)`, which rewards *improvement* and removes the starting-position bias. *Recommended* for truncated 5–10-year windows.
- **Potential-based per-step reward:** `r_t = Φ(s_{t+1}) − Φ(s_t)` at each decision, with value bootstrapping at truncation. This sums (telescopes) to the delta above, and by Ng et al. (1999) it **doesn't change which policy is optimal** while giving much denser feedback. *Recommended implementation.*
- Bounding: Φ ∈ [-1, 1], so deltas fall in [-2, 2]. Halve them or use a MuZero-style min-max normalization in the search.

### 10.6 Normalizers (for options B, D, and E, which need comparable scales)

1. `/ max_j s_k(j)`: scale-free, but jumps when the leader changes.
2. `/ mean of top-8 s_k`: smoother. *Recommended* if a normalizer is needed.
3. `/ Σ_j s_k(j)`: world share (option C).
4. **Baseline-relative:** divide by (or z-score against) the value the *scripted-AI-only* game reaches on the same date, averaged over seeds. This removes drift over the century and measures "better than the default AI would do". It needs a baseline table built once from `-headless -dump` runs.

### 10.7 Reward-hacking risks to watch (Goodhart)

- **Military:** building regiments and leaders inflates the score even if it bankrupts you. The balance operator punishes the resulting industrial collapse only if it happens *within the horizon*.
- **Industrial:** foreign investment counts as a GP. Factory *levels × employment* count, not profit, so the agent could build unprofitable factories that still employ people.
- **Prestige:** rewards war wins and GP status. Possible war spam.
- **Pushing others down:** the cheapest way to lower rival scores may be wars that hurt you too (see G). Also watch for exploits in how scores react to occupation or rebels.
- **Status cliffs:** not score, but civilization and subject status gate rank. A rank-based reward (F) would make "civilize / don't get vassalized" dominate everything.
- **Mitigations:** keep the hard guardrails (no bankruptcy, rebels under control) as *evaluation metrics* rather than reward terms at first, since every extra term is a new thing to game. Add them to the reward only if the agent exploits the gap.

### 10.8 Current recommendation

**Option A** (pairwise ratio margins, softmin across components with τ ≈ 0.1–0.2, rivals = top-8 by total score excluding self, equal or softmax weights), delivered as the **potential-based per-step reward** of §10.5. Keep **G** ready if scorched-earth behavior appears. Track **F** (per-component ranks) and the baseline-relative metrics (10.6 #4) as evaluation dashboards. Open sub-decisions: the value of τ, the rival weighting, and whether to add the absolute-growth term from the start.

### 10.9 Should the reward include an own-growth term (option G)? Discussion, 2026-12-02 (now `DECIDED`, see D7)

**The concern, concretely.** A purely relative reward can go up while the learner gets *poorer*. The ratio margin has a specific bias: **when you're ahead, equal absolute losses on both sides increase your margin.**
- Example: I = 400 and the rival = 300 gives d = 100/700 = 0.143. If both lose 100, it's 300 vs 200, so d = 100/500 = **0.200**.
- So a leading agent is rewarded for mutual-attrition wars and mutually damaging embargoes. When behind, the bias reverses.
- The margin also ignores absolute level: being 2× your rivals in a poor world scores the same as being 2× them in a rich one.

**Candidate form:**
```
Φ_total = α · Φ_rel + (1 − α) · Φ_abs
Φ_abs   = tanh( ln( B(L) / B_ref ) / c )
B(L)    = softmin-balanced own strength over the 3 components (same softmin as Φ_rel, applied to own normalized scores)
B_ref   = the learner's own B at the episode start, or better, the value the scripted-AI-only game reaches for this nation on the same date
          (baseline from -headless -dump runs). That makes Φ_abs "did I develop better than the default AI would have?" and removes drift over the century.
```

**For including it from the start:**
- Cheap insurance against wasting training runs that converge on scorched earth.
- Lower variance. Own growth responds mostly to the learner's own actions, while Φ_rel also moves with 8 rivals' fluctuations driven by the scripted AI and RNG. That noise is unrelated to what the learner did and slows learning.

**Against:**
- It's another knob (α, c) and a second objective that can itself be gamed (e.g. military spam inflates own score).
- It dilutes the owner's stated goal of pushing others down.
- Goodhart: add terms only when an observed exploit demands it.

**Key observation: the risk depends on the action domain.** The scorched-earth levers are war declarations, embargoes, and diplomatic aggression. If the first domain is economic (budget/tax presets, Q3), the learner *can't* pull those levers, and Φ_rel moves mostly through its own growth anyway. The question becomes pressing only when war or diplomatic actions enter the action space.

**Recommendation (awaiting owner):**
1. Implement Φ_abs in code now, which is cheap.
2. **Always log Φ_abs, B(L), and each raw component as evaluation metrics**, and raise an alarm if Φ_rel rises while B(L) falls.
3. Default to α = 1 (pure relative, matching the owner's intent) while the action space is purely economic.
4. Revisit before adding war or diplomatic actions. Expected setting at that point: α ≈ 0.8.
