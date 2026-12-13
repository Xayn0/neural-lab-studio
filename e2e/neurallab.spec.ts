import { expect, test, type Page } from '@playwright/test';

const tid = (page: Page, id: string) => page.getByTestId(id);

let runtimeErrors: string[] = [];

test.beforeEach(async ({ page }) => {
  runtimeErrors = [];
  page.on('pageerror', (err) => runtimeErrors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    const url = msg.location().url ?? '';
    if (/favicon/i.test(text) || /favicon/i.test(url)) return;
    runtimeErrors.push(`console.error: ${text}`);
  });
  await page.goto('/');
  await expect(tid(page, 'neurallab-app')).toBeVisible();
});

test.afterEach(async ({ page }) => {
  await expectNoHorizontalOverflow(page);
  expect(runtimeErrors, 'no page errors or console errors').toEqual([]);
});

async function expectNoHorizontalOverflow(page: Page) {
  const overflow = await page.evaluate(() => {
    const doc = document.documentElement;
    const body = document.body;
    return {
      doc: doc.scrollWidth - doc.clientWidth,
      body: body.scrollWidth - body.clientWidth,
    };
  });
  expect(overflow.doc, 'documentElement horizontal overflow (px)').toBeLessThanOrEqual(1);
  expect(overflow.body, 'body horizontal overflow (px)').toBeLessThanOrEqual(1);
}

async function readNumber(page: Page, id: string): Promise<number> {
  const text = (await tid(page, id).innerText()).replace(/[, ]/g, '');
  const match = text.match(/\d+/);
  return match ? Number(match[0]) : Number.NaN;
}

test('Backprop Arena boots and trains on +50 Epochs', async ({ page }, testInfo) => {
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await expect(tid(page, 'network-canvas')).toBeVisible();

  const before = await readNumber(page, 'epoch-counter');
  expect(Number.isFinite(before)).toBe(true);

  await tid(page, 'btn-backprop-burst').click();
  await expect.poll(() => readNumber(page, 'epoch-counter'), { timeout: 15_000 }).toBeGreaterThan(before);

  await page.screenshot({ path: `e2e/screenshots/backprop-${testInfo.project.name}.png` });
});

test('3D Loss Race renders racers and switches landscape', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-landscape').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await expect(tid(page, 'racer-leaderboard')).toBeVisible();

  await tid(page, 'landscape-select').selectOption('rosenbrock');
  await expect(tid(page, 'landscape-select')).toHaveValue('rosenbrock');
  await expect(tid(page, 'lab-canvas')).toBeVisible();

  await page.screenshot({ path: `e2e/screenshots/landscape-${testInfo.project.name}.png` });
});

test('Transformer Attention presets and causal mask', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-attention').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();

  await tid(page, 'preset-winograd-tripped').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();

  await tid(page, 'btn-causal-mask').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();

  await page.screenshot({ path: `e2e/screenshots/attention-${testInfo.project.name}.png` });
});

test('Attention lab discloses hand-crafted weights and trains the toy model in the browser', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-attention').click();
  await expect(tid(page, 'attention-weights-badge')).toContainText('not learned');

  await tid(page, 'attention-mode-random').click();
  await expect(tid(page, 'attention-weights-badge')).toContainText('Random');
  await tid(page, 'btn-attention-reroll').click();

  await tid(page, 'attention-mode-trained').click();
  await tid(page, 'btn-toy-train').click();
  await expect.poll(() => readNumber(page, 'toy-step'), { timeout: 15_000 }).toBeGreaterThan(20);
  await tid(page, 'btn-toy-train').click();
  await tid(page, 'btn-toy-burst').click();
  await expect.poll(async () => (await tid(page, 'toy-accuracy').innerText()).trim(), { timeout: 15_000 }).toMatch(/^\d+%$/);
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await page.screenshot({ path: `e2e/screenshots/attention-trained-${testInfo.project.name}.png` });
});

test('six lab tabs wrap without horizontal overflow and expose the MuJoCo 3D link', async ({ page }) => {
  const tabs = ['backprop', 'landscape', 'attention', 'convolution', 'diffusion', 'qlearning'];
  for (const id of tabs) await expect(tid(page, `lab-tab-${id}`)).toBeVisible();
  await expect(tid(page, 'link-mujoco-3d')).toHaveAttribute('href', 'https://xayn0.github.io/mujoco-rl-3d/');

  // Every tab button must sit fully inside the viewport (no clipped or off-screen tabs).
  const viewport = page.viewportSize();
  for (const id of tabs) {
    const box = await tid(page, `lab-tab-${id}`).boundingBox();
    expect(box, `${id} tab box`).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(-1);
    expect(box!.x + box!.width).toBeLessThanOrEqual(viewport!.width + 1);
  }
  await expectNoHorizontalOverflow(page);
});

test('Convolution Lab sweeps a kernel and accepts custom drawing', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-convolution').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await tid(page, 'conv-kernel-laplacian').click();
  await tid(page, 'conv-pattern-robot-face').click();
  await expect.poll(() => tid(page, 'conv-readout').innerText(), { timeout: 10_000 }).toMatch(/\d+% of 26×26/);

  const canvas = tid(page, 'lab-canvas');
  // On phones the controls sit below the canvas, so earlier clicks may have scrolled it away.
  await canvas.scrollIntoViewIfNeeded();
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.6, { steps: 6 });
  await page.mouse.up();
  await expect(tid(page, 'conv-pattern-custom')).toHaveAttribute('aria-pressed', 'true');

  await page.screenshot({ path: `e2e/screenshots/convolution-${testInfo.project.name}.png` });
});

test('Diffusion Lab denoises noise into art and scrubs the schedule', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-diffusion').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await tid(page, 'btn-diffusion-field').click();
  await tid(page, 'sampler-ddpm').click();
  await tid(page, 'btn-diffusion-timelapse').click();
  await expect
    .poll(async () => Number.parseFloat(await tid(page, 'diffusion-t-value').innerText()), { timeout: 15_000 })
    .toBeLessThan(0.6);

  await tid(page, 'diffusion-t-slider').fill('0.5');
  await expect(tid(page, 'diffusion-t-value')).toHaveText('0.50');
  await page.screenshot({ path: `e2e/screenshots/diffusion-${testInfo.project.name}.png` });
});

test('Q-Learning Arena trains with a +100 episode burst', async ({ page }, testInfo) => {
  await tid(page, 'lab-tab-qlearning').click();
  await expect(tid(page, 'lab-canvas')).toBeVisible();
  const before = await readNumber(page, 'ql-episodes');
  await tid(page, 'btn-ql-burst').click();
  await expect.poll(() => readNumber(page, 'ql-episodes'), { timeout: 15_000 }).toBeGreaterThanOrEqual(before + 100);

  await tid(page, 'ql-tool-wall').click();
  await tid(page, 'lab-canvas').scrollIntoViewIfNeeded();
  const box = (await tid(page, 'lab-canvas').boundingBox())!;
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.4);
  await page.screenshot({ path: `e2e/screenshots/qlearning-${testInfo.project.name}.png` });
});

test('Export bar switches to 9:16 framing and snapshots PNG', async ({ page }, testInfo) => {
  const aspect = tid(page, 'aspect-btn-reels-9-16');
  if (!(await aspect.isVisible())) {
    await tid(page, 'btn-creator-studio').click();
  }
  await expect(aspect).toBeVisible();
  await aspect.click();

  await expect(tid(page, 'lab-canvas')).toBeVisible();
  await expectNoHorizontalOverflow(page);

  // The snapshot may trigger a download; tolerate either a download or an in-page save.
  const download = page.waitForEvent('download', { timeout: 5_000 }).catch(() => null);
  await tid(page, 'btn-snapshot-png').click();
  await download;

  await page.screenshot({ path: `e2e/screenshots/portrait-${testInfo.project.name}.png` });
});
