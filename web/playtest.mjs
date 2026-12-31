// Runs both suites in the browser build on a page of its own, checks that every
// test passed its pixel check and that the results survive a reload.
// Adapted from gizlet/hop-relay (MIT).
import { chromium } from "playwright";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";

const sdk = process.env.GIZLET_INPUT_SDK;
if (!sdk) throw Error("Set GIZLET_INPUT_SDK to gizlet/device-input's web/src, or run ./scripts/dev.sh test-web");

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (request, response) => {
  const path = new URL(request.url, "http://localhost").pathname;
  const sdkFile = /^\/sdk\/input\/(?:\d+\.\d+\.\d+\/)?([\w.-]+\.js)$/.exec(path)?.[1];
  if (sdkFile) {
    try {
      const body = await readFile(join(sdk, sdkFile === "1.js" ? "index.js" : sdkFile));
      response.writeHead(200, { "Content-Type": "text/javascript" });
      return response.end(body);
    } catch { return response.writeHead(404).end(); }
  }
  const name = path === "/gpu-bench/" ? "index.html" : /^\/gpu-bench\/([\w.-]+)$/.exec(path)?.[1];
  try {
    if (!name || !types[extname(name)]) throw Error();
    const bytes = await readFile(new URL(`../dist/web/${name}`, import.meta.url));
    response.writeHead(200, { "Content-Type": types[extname(name)] });
    response.end(bytes);
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage({ viewport: { width: 560, height: 700 }, hasTouch: true, deviceScaleFactor: 2 });
  await page.addInitScript(() => {
    globalThis.gbTestSeconds = 1;
    // The GPUs of PCs have no ETC1, so this page has to do without it too.
    const list = WebGLRenderingContext.prototype.getSupportedExtensions;
    WebGLRenderingContext.prototype.getSupportedExtensions = function () {
      return list.call(this).filter(name => name !== "WEBGL_compressed_texture_etc1");
    };
  });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") console.error(message.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/gpu-bench/`);
  const canvas = page.locator("canvas");
  const screen = (name, timeout = 60_000) => page.locator(`canvas[data-screen="${name}"]`).waitFor({ timeout });
  const press = async key => {
    await page.keyboard.down(key);
    await page.waitForTimeout(250);
    await page.keyboard.up(key);
    await page.waitForTimeout(250);
  };
  // Starts the suite that the cursor is on and returns the tests of its result.
  const run = async (suite, timeout) => {
    await press("Enter");
    await screen("Run");
    console.log(`Running ${suite} in the browser…`);
    await screen("Result", timeout);
    const data = await canvas.evaluate(c => ({ ...c.dataset }));
    const saved = JSON.parse(await page.evaluate(() => localStorage.getItem("io.gizlet.gpu-bench.results.v1")));
    const { tests } = saved.reduce((a, b) => (a.ran_at > b.ran_at ? a : b));
    const failed = Object.entries(tests).filter(([, test]) => !["PASS", "UNSUPPORTED"].includes(test.status));
    if (failed.length) throw Error(`${suite} failed in the browser:\n${failed.map(([key, test]) => `${key}: ${test.diagnostic?.message}`).join("\n")}`);
    if (data.verified !== "true") throw Error(`A pixel check failed in the browser: ${JSON.stringify(data)}`);
    if (!(Number(data.composite) > 0)) throw Error(`No composite score: ${JSON.stringify(data)}`);
    const passed = Object.values(tests).filter(test => test.status === "PASS").length;
    console.log(`${suite}: composite ${data.composite}, all ${passed} tests passed`);
    return tests;
  };
  await screen("Home");
  await canvas.click();
  await run("Basic", 300_000);
  // The ranking lists the run beside a packed reference result, and Compare opens with the two.
  await press("Enter");
  await screen("Rank");
  await press("Enter");
  await screen("Compare");
  // B. On a page of its own Emscripten's GLFW cancels Backspace before gizlet-input sees it; J is B too.
  await press("KeyJ");
  await screen("Rank");
  await press("KeyJ");
  await screen("Result");
  // The case's on-screen B button goes back too.
  await page.getByRole("button", { name: "B", exact: true }).click({ delay: 250 });
  await screen("Home");
  // Full is the row below Basic.
  await press("ArrowDown");
  const full = await run("Full", 1_200_000);
  if (full.tex_compressed.hw_route?.blocks !== "s3tc_dxt1") throw Error("tex_compressed did not read S3TC on a GPU without ETC1");
  await page.reload();
  await screen("Home");
  const saved = await canvas.getAttribute("data-results");
  if (saved !== "2") throw Error(`The results were not kept after reloading (results=${saved})`);
  if (errors.length) throw Error(`Page errors: ${errors.join("; ")}`);
  console.log("Standalone page: ran both suites, verified, ranked, compared and kept the results");
} finally {
  await browser.close();
  server.close();
}
