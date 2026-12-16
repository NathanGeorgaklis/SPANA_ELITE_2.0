// Browser check of the crossing review page (DECISIONS 2026-12-16): real Chrome, headless, driven over the DevTools
// protocol with real key presses and mouse clicks. Gives N answers (a scripted mix of Y / U / N, every No with one
// wrong letter clicked), closes Chrome, reopens it on the same profile, checks the answers came back, presses
// Export and writes the downloaded file's path and the answers it gave to OUT.json.
//
//   node tools/sam2_review_browser_check.mjs CHROME REVIEW_DIR PROFILE_DIR DOWNLOAD_DIR N OUT.json
import { spawn } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [chrome, reviewDir, profile, downloads, nStr, outPath] = process.argv.slice(2);
const N = Number(nStr);
const PORT = 9300 + Math.floor(Math.random() * 500);
const sleep = ms => new Promise(r => setTimeout(r, ms));
mkdirSync(downloads, { recursive: true });

async function launch() {
  const proc = spawn(chrome, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${resolve(profile)}`,
    "--no-first-run", "--no-default-browser-check", "--allow-file-access-from-files", "about:blank"], { stdio: "ignore" });
  for (let k = 0; k < 100; k++) {
    try { const t = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json(); const p = t.find(x => x.type === "page"); if (p) return { proc, page: p }; }
    catch (e) { /* not up yet */ }
    await sleep(100);
  }
  throw new Error("Chrome did not start");
}

function connect(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const waiting = new Map(), events = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); } else events.push(d); };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const k = ++id; waiting.set(k, d => d.error ? rej(new Error(method + ": " + d.error.message)) : res(d.result));
    ws.send(JSON.stringify({ id: k, method, params }));
  });
  return new Promise(r => { ws.onopen = () => r({ ws, send, events }); });
}

async function evaluate(c, expr) {
  const r = await c.send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(expr + ": " + JSON.stringify(r.exceptionDetails));
  return r.result.value;
}
async function key(c, k) {
  await c.send("Input.dispatchKeyEvent", { type: "keyDown", key: k, text: k.length === 1 ? k : undefined,
    code: k.length === 1 ? "Key" + k.toUpperCase() : k, windowsVirtualKeyCode: k.length === 1 ? k.toUpperCase().charCodeAt(0) : 39 });
  await c.send("Input.dispatchKeyEvent", { type: "keyUp", key: k });
  await sleep(80);
}
async function click(c, selectorExpr) {
  const box = await evaluate(c, `(() => { const e = ${selectorExpr}; e.scrollIntoView({block: "center"}); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
  for (const type of ["mousePressed", "mouseReleased"])
    await c.send("Input.dispatchMouseEvent", { type, x: box[0], y: box[1], button: "left", clickCount: 1 });
  await sleep(120);
}
async function open(c) {
  await c.send("Page.enable");
  await c.send("Page.navigate", { url: pathToFileURL(join(resolve(reviewDir), "index.html")).href });
  for (let k = 0; k < 50; k++) { await sleep(100); if (await evaluate(c, "document.readyState === 'complete' && !!document.getElementById('count').textContent")) return; }
  throw new Error("page did not load");
}

// ---------------------------------------------------------------- session 1: answer N
let { proc, page } = await launch();
let c = await connect(page.webSocketDebuggerUrl);
await open(c);
const total = await evaluate(c, "SLOTS.length");
if (total < N) throw new Error(`only ${total} answers on the page`);
const plan = Array.from({ length: N }, (_, k) => (k % 5 === 2 ? "n" : k % 5 === 4 ? "u" : "y"));
const given = [];
for (const v of plan) {
  const s = await evaluate(c, "(() => { const s = SLOTS[state.at]; return {item: D.items[s.i].id, n: s.n, placed: D.items[s.i].answers[s.n - 1].placed}; })()");
  await key(c, v);
  const rec = { item: s.item, answer: s.n, value: { y: "yes", n: "no", u: "cant" }[v], wrong: [] };
  if (v === "n") {
    const L = s.placed[s.placed.length - 1];
    await click(c, `[...document.querySelectorAll('.answer.current .chip')].find(b => b.textContent === ${JSON.stringify(L)})`);
    rec.wrong = [L];
    await key(c, "ArrowRight");
  }
  given.push(rec);
}
const counter1 = await evaluate(c, "document.getElementById('count').textContent");
const warn1 = await evaluate(c, "getComputedStyle(document.getElementById('warn')).display");
await c.send("Browser.close").catch(() => {});
c.ws.close();
await new Promise(r => proc.on("exit", r));

// ---------------------------------------------------------------- session 2: reopen, check, export
({ proc, page } = await launch());
c = await connect(page.webSocketDebuggerUrl);
await c.send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: resolve(downloads), eventsEnabled: true });
await open(c);
const counter2 = await evaluate(c, "document.getElementById('count').textContent");
const before = new Set(readdirSync(downloads));
await click(c, "document.getElementById('export')");
let file = null;
for (let k = 0; k < 50 && !file; k++) { await sleep(100); file = readdirSync(downloads).find(f => !before.has(f) && f.endsWith(".json")); }
await c.send("Browser.close").catch(() => {});
c.ws.close();
await new Promise(r => proc.on("exit", r));
if (!file) throw new Error("no export downloaded");
const exported = JSON.parse(readFileSync(join(downloads, file), "utf8"));
writeFileSync(outPath, JSON.stringify({ given, counter_before_close: counter1, saving_warning_shown: warn1 !== "none",
  counter_after_reopen: counter2, export_file: join(resolve(downloads), file), exported }, null, 1));
console.log(`gave ${given.length}; before close: "${counter1}"; after reopen: "${counter2}"; exported ${exported.answers.length} -> ${file}`);
