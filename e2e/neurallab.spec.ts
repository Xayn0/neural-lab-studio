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

test('Creator Studio switches to 9:16 Reels and snapshots PNG', async ({ page }, testInfo) => {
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

  await page.screenshot({ path: `e2e/screenshots/reels-${testInfo.project.name}.png` });
});
