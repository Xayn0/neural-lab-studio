# NeuralLab Studio

An interactive deep-learning lab that runs entirely in the browser. Six small labs (backpropagation, optimizers on loss surfaces, self-attention, convolution, diffusion / flow matching and tabular Q-learning) each compute their numbers live in TypeScript, with no backend and no pre-recorded animations.

**Live demo:** <https://xayn0.github.io/neural-lab-studio/>

| Backprop on two spirals | Optimizers on a saddle | Attention learned in the browser |
|---|---|---|
| ![Backprop lab: an [8, 8] tanh MLP separating two spirals, with the live weight graph and per-layer gradient bars](docs/screenshots/backprop.png) | ![Loss landscape lab: six optimizers racing down a saddle surface](docs/screenshots/loss-landscape.png) | ![Attention lab in trained mode: a one-layer attention model has learned the anti-diagonal pattern for sequence reversal](docs/screenshots/attention-trained.png) |

## What it does

| Lab | You can | Computed live |
|---|---|---|
| Backprop | Train an MLP on 2-D toy datasets, paint your own points, inspect neurons | Forward pass, reverse-mode gradients, optimizer updates, decision boundary on a 56×56 grid |
| Loss landscapes | Race SGD, Momentum, Nesterov, RMSProp, Adam and AdamW on 8 analytic surfaces in 3-D | Closed-form f(x, y) and ∇f, every optimizer step, LR schedules |
| Self-attention | Inspect multi-head attention on a sentence, or train a tiny attention model on a toy task and watch the pattern emerge | Scores, causal mask, softmax, entropy; in trained mode also the full forward/backward pass and Adam |
| Convolution | Sweep 10 kernels over 6 patterns or your own drawing | Valid 3×3 cross-correlation, ReLU, 2×2 max-pool, the dot product under the sliding window |
| Diffusion & flow matching | Denoise 560 particles onto 6 target shapes with DDPM, DDIM or flow matching | Exact score / velocity of the noised Gaussian-mixture target, reverse-time integration |
| Q-learning | Train Q-learning, SARSA and Expected SARSA on 5 grid worlds you can repaint | ε-greedy rollouts and TD updates of the Q-table |

A small export bar can save the current canvas as a PNG or record it with `MediaRecorder` (WebM where supported), optionally framed at 9:16, 16:9 or 1:1.

## How it works, and what is computed for real

Everything under `src/ml/` is plain, deterministic TypeScript (seeded mulberry32 PRNG, no `Math.random`), unit-tested independently of the UI.

### Backprop (`src/ml/mlp.ts`)

A fully connected `[2, ...hidden, 1]` network with tanh, ReLU, leaky ReLU, Swish or GELU hidden units and a sigmoid output, trained full-batch on binary cross-entropy plus an L2 penalty:

```
z⁽ˡ⁾ = W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾,   a⁽ˡ⁾ = σ(z⁽ˡ⁾)
L = mean BCE(p, y) + (λ/2)‖W‖²,   ∂L/∂z_out = p − y
δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀ δ⁽ˡ⁺¹⁾) ⊙ σ′(z⁽ˡ⁾),   ∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ a⁽ˡ⁻¹⁾ᵀ
```

Gradients are derived by hand (reverse mode, Rumelhart, Hinton & Williams 1986) and checked against central finite differences for every activation in `src/ml/__tests__/mlp.test.ts`. Optimizers: SGD, Momentum, Nesterov, RMSProp, Adam (Kingma & Ba 2015) and AdamW with decoupled weight decay (Loshchilov & Hutter 2019). The gradient-flow panel shows the RMS of ∂L/∂W per weight matrix. The four story presets (underfitting, clean fit, overfitting, vanishing gradients) each make a claim, and `mlp-v2.test.ts` checks it, for example that the overfitting net is at least 10 points less accurate on fresh samples than on its training set.

### Loss landscapes (`src/ml/landscapes.ts`, `src/ml/optimizers.ts`)

Eight closed-form surfaces with analytic gradients (scaled saddle, Rosenbrock, Beale, Himmelblau, Rastrigin, Ackley, Styblinski–Tang, an asymmetric double well), rendered by a small software 3-D renderer (perspective projection, painter's-algorithm quad sorting, Lambert shading).

```
Momentum   v ← μv − η∇f(θ),          θ ← θ + v
Nesterov   v ← μv − η∇f(θ + μv),     θ ← θ + v       (Nesterov 1983; Sutskever et al. 2013)
RMSProp    s ← ρs + (1 − ρ)g²,       θ ← θ − ηg / (√s + ε)
Adam       bias-corrected first/second moments        (Kingma & Ba 2015)
AdamW      Adam step + decoupled decay θ ← θ − ηλθ    (Loshchilov & Hutter 2019)
```

Constant, cosine and warmup-plus-cosine learning-rate schedules are supported. Each story preset's blurb (e.g. "SGD keeps jittering at η = 0.3 but settles under a cosine schedule") is asserted in `optimizers-v2.test.ts`.

### Self-attention (`src/ml/attention/`)

The attention math in `scaledDotProduct.ts` is standard scaled dot-product attention (Vaswani et al. 2017), written out so every matrix can be drawn:

```
Q = XW_Q,  K = XW_K,  V = XW_V
A = softmax(QKᵀ / (τ√d_k) + M)    M = −∞ above the diagonal when the causal mask is on
out = AV,   H_i = −Σ_j A_ij log₂ A_ij
```

It is tested against a brute-force reference, for permutation equivariance, for the τ → ∞ / τ → 0 limits and for numerical stability. The lab feeds it from three weight sources, and the UI labels which one is active:

- **Hand-crafted (default).** The 16-d token embeddings come from hand-written English word lists (`handcraftedLexicon.ts`: animate/inanimate nouns, pronouns, "agent" and "object" predicate cues, and so on), sinusoidal positions and a character hash. A hand-written rule (`applyContextualCuePropagation`) copies predicate cues onto pronouns, and the four heads' W_Q / W_K are hand-set (`handcraftedHeads.ts`). **These are not learned weights.** The Winograd example ("…because it was fragile" → crate, "…because it tripped" → robot) flips because "fragile" and "tripped" are on those lists; with a word the lists don't contain, Head 0 has no clear preference (this is tested). Each example sentence's note describes what the features really produce, including the presets where they fail (negation scope, garden-path, multi-hop, arithmetic), and `attention-presets.test.ts` checks every one of those notes.
- **Random init.** Seeded Gaussian token embeddings plus sinusoidal positions and N(0, 1/d) projections: untrained attention, for comparison.
- **Trained (toy task).** A one-layer, two-head attention model (learned token and position embeddings, W_Q, W_K, W_V and a linear read-out, about 1.2k parameters) trained in the browser with Adam on random digit sequences. The tasks are reversing the sequence, copying the previous token (causal) and the running maximum (causal). The backward pass through softmax attention is derived by hand (`trainableAttention.ts`) and checked against central finite differences for every parameter. Tests also check that each task reaches more than 97% held-out accuracy and that the attention mass moves onto the positions the task needs (for example the anti-diagonal for reversal).

### Convolution (`src/ml/convolution.ts`)

A fixed, untrained filter pipeline on a 28×28 grid: valid 3×3 cross-correlation (28 → 26), ReLU, 2×2 max-pool (26 → 13). The kernels are Sobel X/Y, gradient magnitude √(Gx² + Gy²), Laplacian, sharpen, Gaussian blur, emboss, a diagonal Gabor-like filter, box blur and a user-editable 3×3 kernel. The panel shows the exact patch ⊙ kernel products under the sliding window.

### Diffusion and flow matching (`src/ml/diffusion.ts`)

Each target shape is an equal-weight isotropic Gaussian mixture, so the noised marginal under the VP schedule is itself a Gaussian mixture and its score is exact:

```
p_t(x) = Σ_k (1/K) N(x; α_t μ_k, (α_t² s_k² + σ_t²) I)
∇ log p_t(x) = Σ_k r_k(x) (α_t μ_k − x) / (α_t² s_k² + σ_t²)
```

- **DDPM** (Ho et al. 2020): Euler–Maruyama on the reverse-time VP-SDE (Song et al. 2021, *Score-Based Generative Modeling through SDEs*), `dx = [βx/2 + β∇log p_t] dt + √β dw`.
- **DDIM** (Song, Meng & Ermon 2021): the deterministic η = 0 update `x_s = α_s x̂₀ + σ_s ε̂` with Tweedie's x̂₀ = (x + σ_t² ∇log p_t)/α_t.
- **Flow matching** (Lipman et al. 2023; rectified flow, Liu et al. 2023): straight paths x_t = (1 − t)x₀ + tε with the exact marginal velocity E[ε − x₀ | x_t], integrated backwards with Heun's method.

Tests check that the score matches the single-Gaussian closed form, that DDIM and flow matching map noise exactly onto μ + sε for a single Gaussian, and that all three samplers land on every target.

### Q-learning (`src/ml/qlearning.ts`)

Tabular Q-learning (Watkins & Dayan 1992), SARSA and Expected SARSA (Sutton & Barto 2018) with seeded ε-greedy exploration, rewards −1 per step, +100 at a goal and −100 in lava. Tests check each algorithm's exact TD target on a hand-built transition, and that on Cliff Walking Q-learning finds the cliff-edge path while SARSA keeps a safer distance (Sutton & Barto, Example 6.6).

## Architecture

```mermaid
flowchart LR
  subgraph ml["src/ml (pure TypeScript, unit-tested)"]
    mlp[mlp.ts]
    opt[optimizers.ts + landscapes.ts]
    att[attention/]
    conv[convolution.ts]
    diff[diffusion.ts]
    ql[qlearning.ts]
    prng[prng.ts]
  end
  subgraph ui["src/components (React)"]
    labs["*Lab.tsx containers"]
    hooks["use* hooks (state + RAF loops)"]
    draw["canvas renderers (draw*.ts)"]
    capture["capture/ (overlay, PNG, video)"]
  end
  prng --> mlp & opt & att & diff & ql
  hooks --> ml
  labs --> hooks
  labs --> draw
  draw --> capture
```

Each lab is a thin container that wires a hook (which owns the engine object in a `ref` and runs its `requestAnimationFrame` loop) to a canvas renderer and a few panel components. All canvases share one `canvasRef`, which the export bar uses for snapshots and recording.

## Tech stack

React 19, TypeScript (strict), Vite 6, Tailwind CSS 4, Canvas 2D, Vitest + Testing Library, Playwright. Capacitor 7 for the optional Android build.

## Run locally

Requires Node.js 22 or newer.

```bash
npm ci
npm run dev          # Vite dev server
npm run build        # tsc -b && vite build -> dist/
npm run preview      # serve dist/
```

## Testing

```bash
npm run typecheck    # tsc --noEmit
npm test             # Vitest: 232 tests (ML engines + App integration)
npx playwright install chromium
npm run build && npm run test:e2e   # 9 Playwright scenarios x 3 viewports (desktop, phone, tablet)
```

The e2e suite fails on any page error, any `console.error` or any horizontal overflow, on all three viewports. CI (`.github/workflows/ci.yml`) runs typecheck, unit tests and build on every push and pull request.

## Project structure

```
src/
  ml/                    numerical engines (no React)
    attention/           scaledDotProduct, handcrafted*, randomWeights, trainableAttention, toyTasks
    mlp.ts  optimizers.ts  landscapes.ts  convolution.ts  diffusion.ts  qlearning.ts  prng.ts
    __tests__/
  components/
    *Lab.tsx             one container per lab
    attention/ backprop/ convolution/ landscape/ qlearning/   per-lab hooks, renderers, panels
    capture/             canvas overlay, PNG / video export
    ui/                  shared controls
  types/lab.ts           shared types and defaults
e2e/                     Playwright specs
docs/screenshots/        README images
```

## Limitations

- **The default attention mode is hand-crafted, not learned.** It shows how Q/K geometry becomes attention weights; it says nothing about how a trained language model attends. The trained mode is real but tiny (8 tokens, 10 symbols, one layer, synthetic tasks), and the word-level tokenizer is not a subword tokenizer.
- **The diffusion score is exact, not learned.** Real diffusion models fit ∇log p_t with a neural network; here the targets are Gaussian mixtures so the score is known in closed form. The lab shows what the samplers do with a perfect score, not how hard it is to learn one.
- **The loss-landscape racers are clamped for display.** Each step is limited to 12% of the domain per axis and RMSProp's step size is scaled by 0.5, so very large learning rates don't fly off the screen. The update rules are otherwise standard.
- The backprop lab uses full-batch training on at most 500 points with a smooth gradient clip; it is a teaching toy, not a training framework.
- The convolution lab uses fixed, hand-picked kernels; nothing is learned there.
- Video recording depends on `HTMLCanvasElement.captureStream` and `MediaRecorder`, so codec and frame rate vary by browser.

## Android build (optional)

The same web build can be wrapped with Capacitor. `build-apk.yml` builds a debug APK on pushes to `main` and attaches it to the rolling `latest-apk` release. To build locally:

```bash
npm run build
npx cap add android                  # first time only; android/ is git-ignored
node scripts/configure-android.mjs   # app name, theme, hardened manifest, icons
npx cap sync android
cd android && ./gradlew assembleDebug
```

## License

[MIT](LICENSE) © 2026 Zayn Alboudi
