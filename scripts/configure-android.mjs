// Idempotent post-`cap add android` hardening: branding, dark theme, locked-down manifest, launcher icons.
// Safe to re-run: every edit checks the current state before writing.
import { copyFile, mkdir, readFile, writeFile, access } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const BG = '#060913';
const APP_NAME = 'NeuralLab Studio';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const main = join(root, 'android', 'app', 'src', 'main');
const res = join(main, 'res');

async function exists(p) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

async function patch(file, transform) {
  const before = await readFile(file, 'utf8');
  const after = transform(before);
  if (after !== before) {
    await writeFile(file, after);
    console.log(`updated ${file.slice(root.length + 1)}`);
  } else {
    console.log(`unchanged ${file.slice(root.length + 1)}`);
  }
}

async function writeIfChanged(file, content) {
  const before = (await exists(file)) ? await readFile(file, 'utf8') : null;
  if (before === content) return;
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, content);
  console.log(`wrote ${file.slice(root.length + 1)}`);
}

const escapeRegExp = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const escapeXml = (s) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function setStringResource(xml, name, value) {
  const re = new RegExp(`(<string\\s+name="${escapeRegExp(name)}"[^>]*>)[\\s\\S]*?(</string>)`);
  if (re.test(xml)) return xml.replace(re, (_, open, close) => `${open}${escapeXml(value)}${close}`);
  return xml.replace('</resources>', `    <string name="${name}">${escapeXml(value)}</string>\n</resources>`);
}

/** Ensures `<item name="itemName">value</item>` exists inside the named style, creating the style if missing. */
function setStyleItem(xml, styleName, itemName, value) {
  const styleRe = new RegExp(`(<style\\s+name="${escapeRegExp(styleName)}"[^>]*>)([\\s\\S]*?)(</style>)`);
  const m = xml.match(styleRe);
  const item = `<item name="${itemName}">${value}</item>`;
  if (!m) {
    const parent = styleName.includes('.') ? '' : ' parent="Theme.AppCompat.Light.NoActionBar"';
    return xml.replace('</resources>', `    <style name="${styleName}"${parent}>\n        ${item}\n    </style>\n</resources>`);
  }
  const itemRe = new RegExp(`<item\\s+name="${escapeRegExp(itemName)}"[^>]*>[\\s\\S]*?</item>`);
  const body = itemRe.test(m[2])
    ? m[2].replace(itemRe, item)
    : `${m[2].replace(/\s*$/, '')}\n        ${item}\n    `;
  return xml.replace(styleRe, (_, open, __, close) => `${open}${body}${close}`);
}

function setApplicationAttribute(xml, attr, value) {
  return xml.replace(/<application\b[^>]*>/, (tag) => {
    const re = new RegExp(`\\sandroid:${attr}="[^"]*"`);
    if (re.test(tag)) return tag.replace(re, ` android:${attr}="${value}"`);
    return tag.replace(/<application/, `<application\n        android:${attr}="${value}"`);
  });
}

if (!(await exists(main))) {
  console.error('android/ project not found. Run `npx cap add android` first.');
  process.exit(1);
}

// --- strings.xml: app name ---
await patch(join(res, 'values', 'strings.xml'), (xml) => {
  let out = setStringResource(xml, 'app_name', APP_NAME);
  out = setStringResource(out, 'title_activity_main', APP_NAME);
  return out;
});

// --- colors + launcher background ---
await writeIfChanged(
  join(res, 'values', 'neurallab_colors.xml'),
  `<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="neurallab_bg">${BG}</color>\n</resources>\n`,
);
await writeIfChanged(
  join(res, 'values', 'ic_launcher_background.xml'),
  `<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">${BG}</color>\n</resources>\n`,
);

// --- styles.xml: dark system bars + window background.
// NOTE: android:background is deliberately NOT set on AppTheme.NoActionBar so native pickers stay readable. ---
await patch(join(res, 'values', 'styles.xml'), (xml) => {
  let out = xml;
  for (const style of ['AppTheme', 'AppTheme.NoActionBar']) {
    out = setStyleItem(out, style, 'android:statusBarColor', '@color/neurallab_bg');
    out = setStyleItem(out, style, 'android:navigationBarColor', '@color/neurallab_bg');
    out = setStyleItem(out, style, 'android:windowBackground', '@color/neurallab_bg');
  }
  return out;
});

// --- AndroidManifest.xml: harden ---
await patch(join(main, 'AndroidManifest.xml'), (xml) => {
  let out = xml;
  out = setApplicationAttribute(out, 'allowBackup', 'false');
  out = setApplicationAttribute(out, 'usesCleartextTraffic', 'false');
  out = setApplicationAttribute(out, 'resizeableActivity', 'true');
  // Strip every <uses-permission>, then re-add INTERNET as the only one.
  out = out.replace(/[ \t]*<uses-permission\b[^>]*\/>[ \t]*\r?\n?/g, '');
  out = out.replace(/\n{3,}/g, '\n\n');
  out = out.replace('</manifest>', '    <uses-permission android:name="android.permission.INTERNET" />\n</manifest>');
  return out;
});

// --- launcher icons ---
const icon512 = join(root, 'public', 'icon-512.png');
if (!(await exists(icon512))) {
  console.error('public/icon-512.png missing. Run `node scripts/render-icons.mjs` first.');
  process.exit(1);
}
for (const density of ['mdpi', 'hdpi', 'xhdpi', 'xxhdpi', 'xxxhdpi']) {
  const dir = join(res, `mipmap-${density}`);
  await mkdir(dir, { recursive: true });
  for (const name of ['ic_launcher', 'ic_launcher_round', 'ic_launcher_foreground']) {
    await copyFile(icon512, join(dir, `${name}.png`));
  }
}
const adaptive = `<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background"/>
    <foreground>
        <inset
            android:drawable="@mipmap/ic_launcher_foreground"
            android:inset="16%" />
    </foreground>
</adaptive-icon>
`;
for (const name of ['ic_launcher', 'ic_launcher_round']) {
  await writeIfChanged(join(res, 'mipmap-anydpi-v26', `${name}.xml`), adaptive);
}

console.log('Android project configured.');
