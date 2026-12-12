# NeuralLab Studio

Interactive 60fps AI & deep-learning visualizer (Web PWA + Android APK) with a built-in **Creator Studio** for recording 9:16 Reels, 16:9 YouTube videos and 1:1 squares straight from the live canvas. Everything runs on-device: no backend, no accounts, no network calls after the first load.

| | |
|---|---|
| 🌐 **Live PWA** | <https://xayn0.github.io/neural-lab-studio/> |
| 📱 **Direct APK** (latest debug build) | <https://github.com/Xayn0/neural-lab-studio/releases/download/latest-apk/NeuralLab-Studio-debug.apk> |

> **Install on Android:** download the APK, open it, and allow "install unknown apps" for your browser/file manager when prompted. Or open the PWA link in Chrome → ⋮ → *Add to Home screen*.

## Companion apps

- **PocketPlay OS** — an offline-first pocket arcade of AI-made mini games: <https://xayn0.github.io/pocketplay-os/>
- **EvoBot Studio** — evolve walking robots with neuroevolution in the browser: <https://xayn0.github.io/evobot-studio/>

## The three labs

### 1. Backprop & Decision Boundary Arena

A real reverse-mode autograd MLP learns 2D classification datasets live (XOR, spirals, rings, moons, or your own custom points). The decision boundary is repainted every frame, gradient flow is animated along the network edges, and each neuron's feature plane can be inspected.

For layer `l` with weights `W^(l)`, biases `b^(l)` and activation `σ` (tanh, ReLU, Swish or GELU):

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

Gradients pass through a smooth C¹ soft-clip (identity below a knee, tanh shoulder above) so absurd learning rates can never overflow the activations. **+50 Epochs** fast-forwards training deterministically from a seeded PRNG.

### 2. 3D Gradient Descent Optimizer Race

SGD, Momentum, RMSProp and Adam start from the same point and race down the same analytic surface. All five landscapes are closed-form `f(x, y)` with exact gradients, rendered as a 3D mesh with each racer's trail:

| Landscape | Formula | What it punishes |
|---|---|---|
| Saddle Point Ravine | `0.35(x² − y²) + 0.08(x⁴ + y⁴)` | Flat saddle directions |
| Rosenbrock Banana Valley | `0.01((1 − x)² + 12(y − x²)²)` | Narrow curved valleys |
| Beale Plateau | `0.02 ln(1 + Σᵢ (cᵢ − x + x·yⁱ)²)` | Vanishing gradients |
| Himmelblau Four Basins | `((x² + y − 11)² + (x + y² − 7)²) / 40` | Choice of basin |
| Rastrigin Egg Carton | `(4.4 + x² − 2.2cos 2πx + y² − 2.2cos 2πy) / 10` | Local minima |

Update rules (`g = ∇f`, optional shared gradient noise so runs stay comparable):

```
SGD        θ ← θ − η g
Momentum   v ← μ v − η g;            θ ← θ + v
RMSProp    s ← ρ s + (1 − ρ) g²;   θ ← θ − η g / (√s + ε)
Adam       m ← β₁ m + (1 − β₁) g;  n ← β₂ n + (1 − β₂) g²
           θ ← θ − η (m / (1 − β₁ᵗ)) / (√(n / (1 − β₂ᵗ)) + ε)
```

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
- Presets include **Winograd coreference** sentences (fragile vs. tripped), the transformer paper, a backprop sentence, a physics-walker sentence and a code snippet.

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
npm test              # Vitest: autograd, optimizers, attention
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
