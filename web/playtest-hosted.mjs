// Runs the benchmark inside a frame sandboxed like the gizlet.io player: the
// page has no storage of its own, so the result must reach the host's.
// Adapted from gizlet/hop-relay (MIT).
import { chromium } from "playwright";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";

const sdk = process.env.GIZLET_INPUT_SDK;
if (!sdk) throw Error("Set GIZLET_INPUT_SDK to gizlet/device-input's web/src, or run ./scripts/dev.sh test-web");

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm" };
const HOST = `<!doctype html><meta charset="utf-8"><title>player</title>
<style>html,body{margin:0;height:100%;background:#000}iframe{width:100%;height:100%;border:0;display:block}</style>
<script type="importmap">{ "imports": { "gizlet-input": "/sdk/input/1.js" } }</script>
<iframe id="game" sandbox="allow-scripts" tabindex="-1"></iframe>
<script type="module">
  import { connectFrame } from "gizlet-input";
  const iframe = document.getElementById("game");
  window.saved = {};
  window.host = connectFrame(iframe, { storage: { load: () => window.saved, save: (k, v) => { if (v === null) delete window.saved[k]; else window.saved[k] = v; } } });
  iframe.src = new URL("/gpu-bench/", location.href.replace("127.0.0.1", "localhost")).href;
</script>`;

const server = createServer(async (request, response) => {
  const path = new URL(request.url, "http://localhost").pathname;
  const sdkFile = /^\/sdk\/input\/(?:\d+\.\d+\.\d+\/)?([\w.-]+\.js)$/.exec(path)?.[1];
  if (sdkFile) {
    try {
      const body = await readFile(join(sdk, sdkFile === "1.js" ? "index.js" : sdkFile));
      response.writeHead(200, { "Content-Type": "text/javascript", "Access-Control-Allow-Origin": "*" });
      return response.end(body);
    } catch { return response.writeHead(404).end(); }
  }
  if (path === "/host.html") {
    response.writeHead(200, { "Content-Type": "text/html" });
    return response.end(HOST);
  }
  const name = path === "/gpu-bench/" ? "index.html" : /^\/gpu-bench\/([\w.-]+)$/.exec(path)?.[1];
  try {
    if (!name || !types[extname(name)]) throw Error();
    let bytes = await readFile(new URL(`../dist/web/${name}`, import.meta.url));
    if (name === "index.html") {
      bytes = Buffer.from(bytes.toString()
        .replace(/"gizlet-input": "[^"]*"/, '"gizlet-input": "/sdk/input/1.js"')
        .replace("<script src=\"./player.js\">", "<script>globalThis.gbTestSeconds = 1;</script><script src=\"./player.js\">"));
    }
    const headers = { "Content-Type": types[extname(name)], "Access-Control-Allow-Origin": "*" };
    const self = `http://${request.headers.host}`;
    if (name.endsWith(".html")) headers["Content-Security-Policy"] = `sandbox allow-scripts allow-pointer-lock; default-src ${self} data: blob:; script-src ${self} blob: 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval'; style-src ${self} 'unsafe-inline'; base-uri 'none'; form-action 'none'`;
    response.writeHead(200, headers);
    response.end(bytes);
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;
const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage({ viewport: { width: 1024, height: 576 } });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${port}/host.html`);
  const game = page.frameLocator("#game");
  const screen = (name, timeout = 60_000) => game.locator(`canvas[data-screen="${name}"]`).waitFor({ timeout });
  const press = async key => {
    await page.keyboard.down(key);
    await page.waitForTimeout(250);
    await page.keyboard.up(key);
    await page.waitForTimeout(250);
  };
  await screen("Home");
  await page.evaluate(() => { document.activeElement?.blur(); window.focus(); });
  if (await game.locator("html.hosted").count() !== 1) throw Error("The page did not see the player");
  if (await game.locator(".grip").first().isVisible()) throw Error("The case's buttons show inside the player");
  await press("Escape");
  await press("Tab");
  if (await game.locator('canvas[data-screen="Home"]').count() !== 1) throw Error("Escape or Tab acted in the app");
  await press("ArrowDown");
  await press("ArrowUp");
  await press("Enter");
  await screen("Run");
  await screen("Result", 300_000);
  const data = await game.locator("canvas").evaluate(c => ({ ...c.dataset }));
  if (data.verified !== "true") throw Error(`A pixel check failed in the player: ${JSON.stringify(data)}`);
  const stored = await page.evaluate(() => window.saved["io.gizlet.gpu-bench.results.v1"]);
  if (!stored || JSON.parse(stored).length !== 1) throw Error("The result did not reach the player's storage");
  const reloaded = page.waitForEvent("framenavigated", f => f !== page.mainFrame());
  await page.evaluate(() => { const f = document.getElementById("game"); f.src = f.src; });
  await reloaded;
  await screen("Home");
  await page.waitForTimeout(300);
  if (await game.locator("canvas").getAttribute("data-results") !== "1") throw Error("The result was not restored from the player's storage");
  if (errors.length) throw Error(`Page errors: ${errors.join("; ")}`);
  console.log("Player frame: ran, verified and kept the result in the host's storage");
} finally {
  await browser.close();
  server.close();
}
