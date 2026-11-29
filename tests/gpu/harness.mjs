/**
 * Shared Node-side launcher for the headless WebGPU harness (Vite dev server + Playwright Chromium).
 */
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { createServer } from 'vite';
import { chromium } from 'playwright';

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

export const CHROMIUM_WEBGPU_ARGS = [
  '--enable-unsafe-webgpu',
  '--enable-features=WebGPU',
  '--use-angle=metal',
  '--ignore-gpu-blocklist',
  // Unquantized timestamp-query results (default builds round to 100 us).
  '--enable-webgpu-developer-features',
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
];

export async function launchHarness({ port = 4197, pagePath = '/tests/gpu/bench.html', verbose = false } = {}) {
  const server = await createServer({
    root: REPO_ROOT,
    configFile: resolve(REPO_ROOT, 'vite.config.ts'),
    server: { port, strictPort: true, host: '127.0.0.1' },
    logLevel: 'error',
  });
  await server.listen();
  const baseUrl = `http://127.0.0.1:${port}`;
  const browser = await chromium.launch({ headless: true, args: CHROMIUM_WEBGPU_ARGS });
  const context = await browser.newContext({ viewport: { width: 1280, height: 760 } });
  const page = await context.newPage();
  const consoleErrors = [];
  const pageErrors = [];
  const externalRequests = [];
  await page.route('**/*', (route) => {
    const url = route.request().url();
    if (url.startsWith(baseUrl) || url.startsWith(`ws://127.0.0.1:${port}`) || url.startsWith('data:') || url.startsWith('blob:')) {
      return route.continue();
    }
    externalRequests.push(url);
    return route.abort();
  });
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
    if (verbose || msg.type() === 'error') console.log(`[browser:${msg.type()}] ${msg.text()}`);
  });
  page.on('pageerror', (err) => {
    pageErrors.push(String(err));
    console.log(`[browser:pageerror] ${err}`);
  });
  await page.goto(`${baseUrl}${pagePath}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  const close = async () => {
    await browser.close();
    await server.close();
  };
  return { server, browser, context, page, baseUrl, consoleErrors, pageErrors, externalRequests, close };
}
