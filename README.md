# NeuralLab Studio

Interactive 60fps AI & deep-learning visualizer (Web PWA + Android APK) with a built-in **Creator Studio** for recording 9:16 Reels, 16:9 YouTube videos and 1:1 squares straight from the live canvas. Everything runs on-device: no backend, no accounts, no network calls after the first load.

| | |
|---|---|
| 🌐 **Live PWA** | <https://xayn0.github.io/neural-lab-studio/> |
| 📱 **Direct APK** (latest debug build) | <https://github.com/Xayn0/neural-lab-studio/releases/download/latest-apk/NeuralLab-Studio-debug.apk> |

> **Install on Android:** download the APK, open it, and allow "install unknown apps" for your browser/file manager when prompted. Or open the PWA link in Chrome → ⋮ → *Add to Home screen*.

## Companion apps

- **MuJoCo 3D** — train a 3D robot with reinforcement learning in the browser: <https://xayn0.github.io/mujoco-rl-3d/>
- **PocketPlay OS** — an offline-first pocket arcade of AI-made mini games: <https://xayn0.github.io/pocketplay-os/>
- **EvoBot Studio** — evolve walking robots with neuroevolution in the browser: <https://xayn0.github.io/evobot-studio/>

## The six labs

### 1. Backprop & Decision Boundary Arena

A real reverse-mode autograd MLP learns 2D classification datasets live (8 datasets: spirals, rings, XOR, moons, checkerboard, Gaussian clusters, sine divide, or your own custom points). The decision boundary is repainted every frame, gradient flow is animated along the network edges, and each neuron's feature plane can be inspected.

For layer `l` with weights `W^(l)`, biases `b^(l)` and activation `σ` (tanh, ReLU, Leaky ReLU, Swish or GELU):

```
z^(l) = W^(l) a^(l-1) + b^(l)          a^(l) = σ(z^(l))
```

The output is a sigmoid probability `p`, trained with binary cross-entropy:

```
L = -[ y·log p + (1 - y)·log(1 - p) ]       dL/dz^(out) = p - y
```

Gradients propagate backwards with the chain rule (every activation has an exact analytic derivative, no finite differences):

```
δ^(l) = (W^(l+1)ᵀ δ^(l+1)) ⊙ σ'(z^(l))
∂L/∂W^(l) = δ^(l) a^(l-1)ᵀ        ∂L/∂b^(l) = δ^(l)
```

Six optimizers (SGD, Momentum, Nesterov, RMSProp, Adam, AdamW), an **L2 regularization** slider and four one-click **story presets** (`Underfitting [2]`, `Clean Fit [8,8]`, `Overfitting [16,16]`, `Deep Tanh [8,8,8]`) make bias/variance and vanishing gradients tangible. A live **per-layer gradient-flow bar** shows the RMS of `∂L/∂W` for every weight matrix and flags *vanishing*, *healthy* or *exploding* flow.

Gradients pass through a smooth C¹ soft-clip (identity below a knee, tanh shoulder above) so absurd learning rates can never overflow the activations. **+50 Epochs** fast-forwards training deterministically from a seeded PRNG.

### 2. 3D Gradient Descent Optimizer Race

SGD, Momentum, Nesterov, RMSProp, Adam and AdamW start from the same point and race down the same analytic surface. All eight landscapes are closed-form `f(x, y)` with exact gradients, rendered as a 3D mesh with each racer's trail:

| Landscape | Formula | What it punishes |
|---|---|---|
| Saddle Point Ravine | `0.35(x² − y²) + 0.08(x⁴ + y⁴)` | Flat saddle directions |
| Rosenbrock Banana Valley | `0.01((1 − x)² + 12(y − x²)²)` | Narrow curved valleys |
| Beale Plateau | `0.02 ln(1 + Σᵢ (cᵢ − x + x·yⁱ)²)` | Vanishing gradients |
| Himmelblau Four Basins | `((x² + y − 11)² + (x + y² − 7)²) / 40` | Choice of basin |
| Rastrigin Egg Carton | `(4.4 + x² − 2.2cos 2πx + y² − 2.2cos 2πy) / 10` | Local minima |
| Ackley Spiky Bowl | `0.2[20(1 − e^(−0.2√((x²+y²)/2))) + e − e^((cos 2πx + cos 2πy)/2)]` | Flat plateaus with spikes |
| Styblinski–Tang Four Valleys | `(Σ x⁴ − 16x² + 5x) / 80` | One global valley among decoys |
| Double-Well Barrier | `¼(x² − 1)² + 0.15y² + 0.1x` | Shallow decoy minimum |

Update rules (`g = ∇f`, optional shared gradient noise so runs stay comparable):

```
SGD        θ ← θ − η g
Momentum   v ← μ v − η g;            θ ← θ + v
Nesterov   v ← μ v − η ∇f(θ + μ v);  θ ← θ + v
RMSProp    s ← ρ s + (1 − ρ) g²;   θ ← θ − η g / (√s + ε)
Adam       m ← β₁ m + (1 − β₁) g;  n ← β₂ n + (1 − β₂) g²
           θ ← θ − η (m / (1 − β₁ᵗ)) / (√(n / (1 − β₂ᵗ)) + ε)
AdamW      Adam step plus decoupled weight decay  θ ← θ − η λ θ
```

A **learning-rate schedule** (`constant`, `cosine`, `warmup-cosine`) scales `η` per step, a **Contour Floor** toggle projects a 2D height map and every trajectory under the translucent 3D surface, and four story presets (`Saddle Escape`, `Banana Valley`, `Local Minima Trap`, `LR Divergence`) set up classic optimizer stories in one tap.

The leaderboard ranks the racers live as they descend.

### 3. Transformer Self-Attention Visualizer

Genuine multi-head scaled dot-product self-attention over a tokenized sentence (`d_model = 16`, `d_head = 8`, up to 24 tokens):

```
Q = X W_Q    K = X W_K    V = X W_V          (per head h)
S_ij^(h) = (Q_i · K_j) / (τ √d_k) + M_ij^causal
A_ij^(h) = softmax_j( S_ij^(h) )
out_i^(h) = Σ_j A_ij^(h) V_j
```

- `τ` is the **temperature** (0.1 – 3.0): low values sharpen attention, high values flatten it toward uniform.
- `M^causal` is `−∞` for `j > i` when the **causal mask** is on (GPT-style: tokens can't see the future) and `0` otherwise.
- Each row's Shannon entropy `H = −Σ_j A_ij log₂ A_ij` is shown so you can see which tokens attend sharply and which are diffuse.
- Twelve presets: **Winograd coreference** (fragile vs. tripped), the transformer paper, a backprop sentence, a physics-walker sentence, a code snippet, plus Python bug tracing, negation scope, a garden-path sentence, multi-hop logic, math chain-of-thought and translation alignment.
- A **Matrix / Arcs / Split** toggle switches between the N×N heatmap, the token arc graph, or both.

### 4. Convolution Kernel Lab

Pure deterministic CNN building blocks on a 28×28 grid: valid 3×3 cross-correlation → ReLU → 2×2 max-pool (28 → 26 → 13).

```
O(r, c) = Σᵢ Σⱼ I(r + i, c + j) · K(i, j)        ReLU(x) = max(0, x)        pool = max over each 2×2 block
```

A glowing 3×3 spotlight sweeps the input while the canvas shows the live dot-product (`patch ⊙ kernel = products`, `Σ I·K`), and the feature map, ReLU and max-pool panels fill in at display refresh rate. Six built-in patterns (Digit 8, Digit 3, Robot Face, Checkerboard, Concentric Rings and a **paintable custom grid** you draw on directly) and ten kernels (Sobel X/Y, Edge Magnitude, Laplacian, Sharpen, Gaussian Blur, Emboss, Diagonal Gabor, Box Blur and an editable 3×3 matrix).

### 5. Diffusion & Flow Matching Lab

Real 2D score-based generation with **560 glowing particles** on six target manifolds (Swiss Roll, Heart, 8-Gaussians Ring, Two Moons, Starburst, DNA Helix). Each target is an exact Gaussian mixture, so the score of every noised marginal is available in closed form (`t = 0` is data, `t = 1` is noise):

```
p_t = Σₖ (1/K) N(α_t μₖ, (α_t² sₖ² + σ_t²) I)        ∇ₓ log p_t(x) = Σₖ rₖ(x) (α_t μₖ − x) / (α_t² sₖ² + σ_t²)
```

- **DDPM** — stochastic reverse VP-SDE (Euler–Maruyama, Langevin-style noise injection).
- **DDIM** — deterministic probability-flow ODE (`η = 0`).
- **Flow Matching** — straight paths `xₜ = (1 − t)x₀ + tε` integrated with the exact marginal velocity `E[ε − x₀ | xₜ]`.

Scrub the noise schedule `t ∈ [0, 1]`, flip between **Forward Noise** and **Reverse Denoise**, overlay the **score / velocity field arrows**, or hit **Noise → Art** for a one-tap timelapse.

### 6. Q-Learning Arena

Deterministic tabular reinforcement learning with **Q-Learning**, **SARSA** and **Expected SARSA** (seeded ε-greedy):

```
Q-Learning       Q(s,a) ← Q + α[r + γ maxₐ′ Q(s′,a′) − Q]
SARSA            Q(s,a) ← Q + α[r + γ Q(s′,a′) − Q]
Expected SARSA   Q(s,a) ← Q + α[r + γ Σₐ′ π(a′|s′) Q(s′,a′) − Q]
```

Five arenas (Cliff Walking, Four Rooms, Lava Bridge, Treasure Maze, Windy Grid) with **click-to-paint walls, lava, goals and start**. Every cell shows four Q-value triangles and a glowing greedy-policy arrow; the agent leaves an animated trail, a live episode-return sparkline tracks learning, and sliders set `α`, `γ` and `ε`. **+100 Episodes** is a turbo burst.

On Cliff Walking, Q-Learning learns the shortest edge-hugging 13-step route while SARSA keeps a safer distance from the lava.

## Creator Studio

Make social-ready clips of any lab without leaving the app:

1. Open **Creator Studio** (expand it from the toolbar on small screens).
2. Pick an aspect: **Reels 9:16**, **YouTube 16:9** or **Square 1:1**. The lab canvas reframes live.
3. Set up the scene — choose a dataset, landscape, preset or temperature — and let the animation run.
4. **Record** to capture the canvas to a video file via the browser's `MediaRecorder` (container/codec depends on what your browser or Android WebView supports), then save or share it.
5. **Snapshot PNG** exports the current frame as a lossless still.

Tips: on Android, exports go through the system share sheet / downloads; on desktop they download directly. Portrait phones are best for 9:16, rotate to landscape for 16:9.

## Local development

Requires Node.js 22+.

```bash
npm ci                # install exact dependencies
npm run dev           # Vite dev server
npm run typecheck     # tsc --noEmit
npm test              # Vitest: autograd, optimizers, attention, convolution, diffusion, Q-learning, App
npm run build         # tsc -b && vite build -> dist/
npm run preview       # serve dist/ locally
```

### End-to-end tests (Playwright)

The suite builds nothing itself, so build first. It serves `dist/` on port **4175** and runs three projects: `desktop` (1280×800), `mobile-phone` (390×844) and `android-tablet` (1024×768). Each test fails on any `pageerror`, non-favicon `console.error`, or horizontal overflow, and saves screenshots to `e2e/screenshots/` (git-ignored).

```bash
npx playwright install chromium
npm run build
npm run test:e2e
```

### Icons

`public/icon.svg` is the source of truth. Re-render the PWA PNGs (transparent backdrop, 192 and 512) with:

```bash
node scripts/render-icons.mjs
```

### Android APK (Capacitor)

```bash
npm run build
npx cap add android                  # first time only; android/ is git-ignored
node scripts/configure-android.mjs   # idempotent: name, dark theme, hardened manifest, launcher icons
npx cap sync android
cd android
./gradlew assembleDebug              # gradlew.bat on Windows
```

The APK lands at `android/app/build/outputs/apk/debug/app-debug.apk`. The configure script locks the app down: cleartext traffic off, backups off, WebView debugging off, and `INTERNET` as the only permission.

## CI / CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | push / PR to `main` | `npm ci`, typecheck, tests, build |
| `deploy-pages.yml` | push to `main`, manual | tests, build, deploy `dist/` to GitHub Pages |
| `build-apk.yml` | push to `main`, manual | tests, build, Capacitor Android debug APK, publishes it to the rolling `latest-apk` release |

The APK job runs with read-only permissions and no persisted credentials; only the separate `publish` job gets `contents: write`. To keep the same signing key across builds (so Android installs it as an update), add a base64-encoded debug keystore as the repository secret `ANDROID_DEBUG_KEYSTORE_B64` — otherwise Gradle generates a fresh one per run.

## Tech

React 19, TypeScript, Vite 6, Tailwind CSS 4, Canvas 2D rendering, Capacitor 7, Vitest, Playwright.
