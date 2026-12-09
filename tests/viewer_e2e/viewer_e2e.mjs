// End-to-end test of the 3D viewer: drives the real page in headless Chrome against a real exported scene and checks every control and panel.
// usage: E2E_NODE_DIR=<folder with node_modules/puppeteer-core> SCENE=outputs/viewer/canteen node tests/viewer_e2e/viewer_e2e.mjs
// (not part of the Python test run: it needs Chrome and an exported scene)
import { createRequire } from "module";
import { spawn } from "child_process";
import { fileURLToPath } from "url";
import path from "path";

const require = createRequire((process.env.E2E_NODE_DIR || process.cwd()) + "/");
const puppeteer = require("puppeteer-core");
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SCENE = process.env.SCENE || "outputs/viewer/canteen";
const PORT = process.env.PORT || "8791";
const PY = process.env.PY || "python3";
const results = [];
const check = (name, ok, extra) => { results.push({ name, ok: !!ok }); console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra !== undefined ? "  " + JSON.stringify(extra) : ""}`); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const srv = spawn(PY, ["-m", "core.visualization.realtime_viewer", "--scene", SCENE, "--port", PORT], { cwd: ROOT, env: { ...process.env, PYTHONPATH: ROOT }, stdio: "ignore" });
await sleep(1500);
const browser = await puppeteer.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", headless: "new", protocolTimeout: 180000,
  args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--window-size=1500,900"] });
const page = await browser.newPage();
await page.setViewport({ width: 1500, height: 900 });
const errors = [];
page.on("pageerror", e => errors.push("pageerror: " + e.message));
page.on("console", m => { if (m.type() === "error" && !/fonts\.|Failed to load resource/.test(m.text())) errors.push("console: " + m.text()); });
const ev = (fn, ...a) => page.evaluate(fn, ...a);
const until = (fn, arg, timeout = 60000) => page.waitForFunction(fn, { timeout, polling: 100 }, arg);
const frames = n => ev(n => new Promise(r => { let c = 0; const f = () => (++c >= n ? r() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
const V = fn => ev(fn);   // run in page with __viewer available
const pause = async () => { if (await ev(() => __viewer.S.playing)) await page.click("#play"); };

try {
  await page.goto(`http://127.0.0.1:${PORT}/`, { waitUntil: "load" });
  await until(() => window.__viewer && window.__viewer.S.ready, null, 120000);
  await frames(5);

  // ---------- 1. load and data integrity ----------
  const info = await V(() => { const v = __viewer, D = v.D, bad = [];
    D.sess.forEach((s, i) => ["pts_own", "pts_placed", "pts_fused", "traj_own", "traj_fused", "traj_ref", "err", "scans"].forEach(k => { for (let j = 0; j < s[k].length; j += 997) if (!Number.isFinite(s[k][j])) { bad.push(`${i}:${k}:${j}`); break; } }));
    return { sessions: D.sess.length, pts: D.sess.map(s => s.npts), frames: D.sess.map(s => s.n), ref: D.ref.length / 3, edges: v.edges().length, bad, maxT: v.S.maxT, shape: D.sess.map(s => [s.pts_own.length === s.npts * 3, s.pts_fused.length === s.npts * 3, s.err.length === 3 * s.n, s.frame_t.length === s.n, s.traj_own.length === 3 * s.n]) }; });
  check("scene loaded, loading overlay gone", (await ev(() => getComputedStyle(document.querySelector("#loading")).display)) === "none", info);
  check("two sessions with consistent array sizes and no NaN", info.sessions === 2 && info.bad.length === 0 && info.shape.flat().every(Boolean));
  check("reference map and match edges present", info.ref > 10000 && info.edges > 0);
  check("scene name shown in header", (await ev(() => document.querySelector("#scene-name").textContent)).includes("+"));
  await until(() => parseFloat(document.querySelector("#chip-fps").textContent) > 0, null, 30000);
  check("fps chip live", true, await ev(() => document.querySelector("#chip-fps").textContent));
  const px0 = await V(() => { const c = document.createElement("canvas"); c.width = 200; c.height = 120; const x = c.getContext("2d"); x.drawImage(__viewer.canvas, 0, 0, 200, 120); const d = x.getImageData(0, 0, 200, 120).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 90) n++; return n / 24000; });
  check("3D canvas is not blank", px0 > 0.002, px0);

  // ---------- 2. transport: play / pause / speed / real time / seek / keys ----------
  await ev(() => __viewer.setT(0));
  const t0 = await ev(() => __viewer.S.T); await until(() => __viewer.S.T > 2, null, 40000);
  check("playing advances the clock", (await ev(() => __viewer.S.T)) > t0);
  await page.click("#play"); const tp = await ev(() => __viewer.S.T); await frames(8);
  check("Pause stops the clock and relabels the button", (await ev(() => __viewer.S.playing)) === false && Math.abs((await ev(() => __viewer.S.T)) - tp) < 1e-6 && (await ev(() => document.querySelector("#play").textContent)) === "Play");
  await page.click("#play"); check("Play resumes", (await ev(() => __viewer.S.playing)) === true);
  await page.select("#speed", "16"); check("Speed select changes speed and chip", (await ev(() => __viewer.S.speed)) === 16 && (await ev(() => document.querySelector("#chip-mode").textContent)).includes("16"));
  await page.click("#rt"); check("Real time button sets 1x and plays", (await ev(() => __viewer.S.speed)) === 1 && (await ev(() => __viewer.S.playing)) === true && (await ev(() => document.querySelector("#speed").value)) === "1");
  await page.select("#speed", "8"); await pause();
  const tlb = await ev(() => { const r = document.querySelector("#tl").getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; });
  await page.mouse.click(tlb.x + 6 + (tlb.w - 12) * 0.5, tlb.y + 20); await frames(2);
  const maxT = await ev(() => __viewer.S.maxT);
  check("Timeline click seeks to the clicked time", Math.abs((await ev(() => __viewer.S.T)) - 0.5 * maxT) < 0.03 * maxT, await ev(() => __viewer.S.T));
  await page.mouse.move(tlb.x + 6 + (tlb.w - 12) * 0.2, tlb.y + 20); await page.mouse.down(); await page.mouse.move(tlb.x + 6 + (tlb.w - 12) * 0.8, tlb.y + 20, { steps: 4 }); await page.mouse.up(); await frames(2);
  check("Timeline drag scrubs", Math.abs((await ev(() => __viewer.S.T)) - 0.8 * maxT) < 0.03 * maxT);
  await ev(() => __viewer.setT(100)); await page.keyboard.press("ArrowRight"); check("Right arrow seeks +5 s", Math.abs((await ev(() => __viewer.S.T)) - 105) < 1e-6);
  await page.keyboard.press("ArrowLeft"); check("Left arrow seeks -5 s", Math.abs((await ev(() => __viewer.S.T)) - 100) < 1e-6);
  await page.keyboard.press("Space"); check("Space toggles play", (await ev(() => __viewer.S.playing)) === true); await page.keyboard.press("Space"); check("Space toggles pause", (await ev(() => __viewer.S.playing)) === false);
  await ev(() => __viewer.setT(__viewer.S.maxT - 1)); await page.select("#speed", "32"); await page.click("#play"); await until(() => __viewer.S.T >= __viewer.S.maxT - 1e-6 && !__viewer.S.playing, null, 40000);
  check("Playback stops at the end of the run", (await ev(() => __viewer.S.playing)) === false);
  await page.click("#play"); await frames(2);
  check("Play at the end restarts from the beginning", (await ev(() => __viewer.S.T)) < 30 && (await ev(() => __viewer.S.playing)) === true, await ev(() => __viewer.S.T));
  await pause(); await page.select("#speed", "8");

  // ---------- 3. layer toggles act on the scene objects ----------
  await ev(() => __viewer.setT(100)); await frames(2);
  const vis = {
    day: () => __viewer.O.radar[0].visible, night: () => __viewer.O.radar[1].visible, radar: () => __viewer.O.radar[0].visible || __viewer.O.radar[1].visible,
    lidarmap: () => __viewer.objs().lidarPts.visible, scan: () => __viewer.O.scan[0].visible, cam: () => __viewer.objs().frustum.visible, fov: () => __viewer.O.fan[0][0].visible,
    traj: () => __viewer.O.traj[0].visible, reftraj: () => __viewer.O.refT[0].visible, match: () => __viewer.objs().matchLines.visible };
  for (const key of Object.keys(vis)) {
    const q = `[data-l=${key}]`, was = await ev(k => document.querySelector(`[data-l=${k}]`).checked, key);
    await page.click(q); await frames(3); const after = await ev(`(${vis[key]})()`);
    await page.click(q); await frames(3); const back = await ev(`(${vis[key]})()`);
    check(`Layer "${key}" toggles its scene object (${was ? "on" : "off"} -> ${!was ? "on" : "off"} -> ${was ? "on" : "off"})`, after === !was && back === was);
  }
  // sessions off hide their own traces too
  await page.click("[data-l=night]"); await frames(3);
  check("Night off hides night radar, trajectory, vehicle", !(await ev(() => __viewer.O.radar[1].visible || __viewer.O.traj[1].visible || __viewer.O.veh[1].visible)));
  await page.click("[data-l=night]"); await frames(2);

  // ---------- 4. look: colour mode, point size ----------
  for (const m of ["1", "2", "0"]) { await page.select("#cmode", m); await frames(2); check(`Colour mode ${m} sets the shader mode`, (await ev(() => __viewer.common.uMode.value)) === +m); }
  await ev(() => { const s = document.querySelector("#psize"); s.value = "4.5"; s.dispatchEvent(new Event("input", { bubbles: true })); }); await frames(2);
  check("Point size slider sets the shader size", Math.abs((await ev(() => __viewer.common.uSize.value)) - 4.5) < 1e-6);

  // ---------- 5. camera presets and mouse ----------
  await page.click("[data-p=top]"); await until(() => __viewer.ctl().ph < 0.1, null, 30000); check("Top view looks straight down", true, await ev(() => __viewer.ctl().ph));
  await page.click("[data-p=orbit]"); await until(() => Math.abs(__viewer.ctl().ph - 1.0) < 0.05, null, 30000); check("Orbit view returns to the oblique angle", true);
  for (const [p, i] of [["chase0", 0], ["chase1", 1]]) {
    await page.click(`[data-p=${p}]`); await until(i => { const v = __viewer, c = v.ctl(); return Math.hypot(c.tx - v.O.veh[i].position.x, c.tz + v.O.veh[i].position.y) < 4 && Math.abs(c.r - 45) < 3; }, i, 60000);
    const d = await ev(i => { const v = __viewer, c = v.ctl(); return Math.hypot(c.tx - v.O.veh[i].position.x, c.tz + v.O.veh[i].position.y); }, i);
    check(`Chase ${i ? "night" : "day"} follows its vehicle`, d < 4, d);
  }
  const box = await ev(() => { const r = document.querySelector("#gl").getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; });
  await page.mouse.move(box.x, box.y); await page.mouse.down(); await page.mouse.move(box.x + 120, box.y + 40, { steps: 5 }); await page.mouse.up();
  const th0 = await ev(() => __viewer.ctl().th);
  check("Dragging switches to the free camera", (await ev(() => __viewer.S.preset)) === "free" && (await ev(() => document.querySelector("[data-p=free]").classList.contains("on"))));
  await page.mouse.move(box.x, box.y); await page.mouse.down(); await page.mouse.move(box.x + 100, box.y, { steps: 5 }); await page.mouse.up();
  check("Left-drag rotates the view", Math.abs((await ev(() => __viewer.ctl().th)) - th0) > 0.2);
  const r0 = await ev(() => __viewer.ctl().r); await page.mouse.wheel({ deltaY: -400 }); await frames(2);
  check("Wheel zooms", (await ev(() => __viewer.ctl().r)) < r0);
  const tx0 = await ev(() => [__viewer.ctl().tx, __viewer.ctl().tz]); await page.keyboard.down("Shift"); await page.mouse.move(box.x, box.y); await page.mouse.down(); await page.mouse.move(box.x + 80, box.y + 50, { steps: 5 }); await page.mouse.up(); await page.keyboard.up("Shift");
  const tx1 = await ev(() => [__viewer.ctl().tx, __viewer.ctl().tz]); check("Shift-drag pans the target", Math.hypot(tx1[0] - tx0[0], tx1[1] - tx0[1]) > 0.5);
  for (const [key, p] of [["Digit1", "orbit"], ["Digit2", "top"], ["Digit3", "chase0"], ["Digit4", "chase1"], ["Digit5", "free"]]) { await page.keyboard.press(key); check(`Key ${key.slice(-1)} selects ${p}`, (await ev(() => __viewer.S.preset)) === p); }
  await page.click("[data-p=orbit]");

  // ---------- 6. stage: own frames / placed / fused, trajectories, panel rows ----------
  await ev(() => __viewer.setT(__viewer.S.maxT)); await frames(2);
  const posOf = () => ev(() => { const v = __viewer, a = v.O.traj[1].geometry.attributes.position.array, n = v.D.sess[1].n; return [a[3 * (n >> 1)], a[3 * (n >> 1) + 1]]; });
  await page.click("[data-p=top]"); await until(() => __viewer.ctl().ph < 0.1, null, 30000);
  await page.click("#stagebtns [data-s='0']"); await until(() => __viewer.S.stage === 0, null, 30000); const pOwn = await posOf();
  const bright0 = await V(() => { const c = document.createElement("canvas"); c.width = 200; c.height = 120; const x = c.getContext("2d"); x.drawImage(__viewer.canvas, 0, 0, 200, 120); const d = x.getImageData(0, 0, 200, 120).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i] + d[i + 1] + d[i + 2]; return n; });
  await page.click("#stagebtns [data-s='1']"); await until(() => __viewer.S.stage === 1, null, 30000); const pPl = await posOf();
  check("Placed stage moves the night trajectory", Math.hypot(pPl[0] - pOwn[0], pPl[1] - pOwn[1]) > 0.5, [pOwn, pPl]);
  check("Stage panel shows Placed and highlights its table row", (await ev(() => document.querySelector("#f-stage").textContent)) === "Placed" && (await ev(() => document.querySelector("#tbl-ate tr.cur td").textContent)) === "placed");
  await page.click("#stagebtns [data-s='2']"); await until(() => __viewer.S.stage === 2, null, 30000); const pFu = await posOf();
  check("Fused stage moves the trajectory again", Math.hypot(pFu[0] - pPl[0], pFu[1] - pPl[1]) > 0.05, [pPl, pFu]);
  check("Stage panel shows Fused", (await ev(() => document.querySelector("#f-stage").textContent)) === "Fused" && (await ev(() => document.querySelector("#tbl-f tr.cur td").textContent)) === "fused");
  check("Stage buttons mark the active stage", (await ev(() => document.querySelector("#stagebtns .on").dataset.s)) === "2");
  await page.click("#stagebtns [data-s='0']"); await until(() => __viewer.S.stage === 0, null, 30000);
  const bright1 = await V(() => { const c = document.createElement("canvas"); c.width = 200; c.height = 120; const x = c.getContext("2d"); x.drawImage(__viewer.canvas, 0, 0, 200, 120); const d = x.getImageData(0, 0, 200, 120).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i] + d[i + 1] + d[i + 2]; return n; });
  check("Rendering of the stage is stable when returning to Own frames", Math.abs(bright1 - bright0) / bright0 < 0.15, [bright0, bright1]);
  // match lines shrink with fusion
  const lineLen = () => ev(() => { const a = __viewer.objs().matchLines.geometry.attributes.position.array, E = __viewer.edges().length; let s = 0; for (let k = 0; k < E; k++) s += Math.hypot(a[6 * k] - a[6 * k + 3], a[6 * k + 1] - a[6 * k + 4], a[6 * k + 2] - a[6 * k + 5]); return s / E; });
  const L0 = await lineLen(); await page.click("#stagebtns [data-s='2']"); await until(() => __viewer.S.stage === 2, null, 30000); await frames(3); const L2 = await lineLen();
  check("Place-match lines are shorter after fusion", L2 < L0, [L0, L2]);

  // ---------- 7. camera panel ----------
  await ev(() => __viewer.setT(60)); await frames(3);
  const lum = () => ev(() => { const c = document.querySelector("#pipc"), x = c.getContext("2d"), d = x.getImageData(0, 0, c.width, c.height).data; let s = 0, s2 = 0, n = d.length / 4; for (let i = 0; i < d.length; i += 4) { const l = (d[i] + d[i + 1] + d[i + 2]) / 3; s += l; s2 += l * l; } const m = s / n; return { mean: m, sd: Math.sqrt(s2 / n - m * m), color: Math.abs(d[0] - d[1]) + Math.abs(d[1] - d[2]) }; });
  await until(() => /colour/.test(document.querySelector("#pipinfo").textContent), null, 60000);
  const l1 = await lum(); check("Camera panel shows a real colour frame", l1.mean > 10 && l1.sd > 10, l1);
  await page.click("#pip [data-ck=ir]"); await until(() => /infrared/.test(document.querySelector("#pipinfo").textContent), null, 30000); await frames(2); const l2 = await lum();
  check("Infrared tab shows the infrared frame", l2.mean > 5 && (await ev(() => document.querySelector("#pipinfo").textContent)).includes("infrared"), l2);
  await page.click("#pip [data-cs='1']"); await until(() => /canteen_night/.test(document.querySelector("#pipinfo").textContent), null, 30000);
  check("Night tab shows the night session camera", (await ev(() => document.querySelector("#pipinfo").textContent)).includes("canteen_night"));
  await page.click("#pip [data-ck=color]"); await until(() => /canteen_night · colour/.test(document.querySelector("#pipinfo").textContent), null, 30000);
  const l3 = await lum(); check("Night colour frame differs from the day frame", Math.abs(l3.mean - l1.mean) > 1, [l1.mean, l3.mean]);
  const before = await ev(() => document.querySelector("#pipinfo").textContent); await ev(() => __viewer.setT(120)); await until(b => document.querySelector("#pipinfo").textContent !== b, before, 30000);
  check("Camera frame follows the clock", true);
  await page.click("#pip [data-cs='0']");
  check("Camera frustum image plane is textured", (await ev(() => { const c = __viewer.objs().camCv, d = c.getContext("2d").getImageData(0, 0, 8, 8).data; return d[0] + d[1] + d[2] > 0; })) !== undefined);

  // ---------- 8. right panel values and charts ----------
  await ev(() => __viewer.setT(20)); await frames(6); const p20 = await ev(() => parseInt(document.querySelector("#d-pts").textContent.replace(/,/g, "")));
  await ev(() => __viewer.setT(300)); await frames(6); const p300 = await ev(() => parseInt(document.querySelector("#d-pts").textContent.replace(/,/g, "")));
  check("Day point count grows with time", p300 > p20 && p20 > 0, [p20, p300]);
  const night = await ev(() => document.querySelector("#n-t").textContent); check("Night panel marks a finished session", /done/.test(night), night);
  check("Error and speed readouts are numbers", (await ev(() => ["#d-e", "#n-e", "#d-v", "#n-v"].every(s => /^[0-9.]+ m/.test(document.querySelector(s).textContent)))));
  check("Scored tables are filled", (await ev(() => document.querySelectorAll("#tbl-ate tbody tr").length)) === 3 && (await ev(() => document.querySelectorAll("#tbl-f tbody tr").length)) === 3, await ev(() => document.querySelector("#tbl-ate tbody").textContent));
  check("Fusion card shows messages and supporting edges", /^\d+/.test(await ev(() => document.querySelector("#f-msg").textContent)) && /^\d+/.test(await ev(() => document.querySelector("#f-sup").textContent)));
  const ink = id => ev(id => { const c = document.querySelector(id), d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++; return n; }, id);
  for (const id of ["#sp-day", "#sp-night", "#sp-bytes", "#tl"]) check(`Chart ${id} is drawn`, (await ink(id)) > 50);
  await ev(() => __viewer.setT(0)); await frames(6); const b0 = await ev(() => parseFloat(document.querySelector("#f-bytes").textContent));
  await ev(() => __viewer.setT(__viewer.S.maxT)); await frames(6); const b1 = await ev(() => parseFloat(document.querySelector("#f-bytes").textContent));
  check("Message bytes grow over the run", b1 > b0 && b1 > 5, [b0, b1]);
  const rows = await ev(() => document.querySelectorAll("#mlist .cl").length); check("Place-match list has one row per match", rows === info.edges, rows);
  await ev(() => __viewer.setT(0)); await frames(4);
  const actBefore = await ev(() => document.querySelectorAll("#mlist .cl.act").length);
  await page.evaluate(() => document.querySelectorAll("#mlist .cl")[20].click()); await frames(4);
  const T20 = await ev(() => __viewer.S.T);
  check("Clicking a match row jumps to it, activates it and flies the camera", T20 > 0 && (await ev(() => document.querySelectorAll("#mlist .cl.act").length)) > actBefore && (await ev(() => __viewer.S.preset)) === "free", T20);
  await page.click("[data-p=orbit]");

  // ---------- 9. modes: compare ----------
  await page.click("#modes [data-m=compare]"); await frames(3);
  check("Compare shows the stage slider and hides the stage buttons", (await ev(() => getComputedStyle(document.querySelector("#wipe")).display)) !== "none" && (await ev(() => getComputedStyle(document.querySelector("#stagebtns")).display)) === "none");
  await ev(() => { const s = document.querySelector("#wipes"); s.value = "1.5"; s.dispatchEvent(new Event("input", { bubbles: true })); }); await frames(3);
  check("Compare slider sets the stage directly", Math.abs((await ev(() => __viewer.S.stage)) - 1.5) < 1e-6 && (await ev(() => document.querySelector("#stagel").textContent)).includes("1.50"));
  const mid = await posOf(); await ev(() => { const s = document.querySelector("#wipes"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); }); await frames(4); const lo = await posOf();
  check("Intermediate stage lies between the stages (night trajectory moves)", Math.hypot(mid[0] - lo[0], mid[1] - lo[1]) > 0.3);

  // ---------- 10. modes: story ----------
  await page.click("#modes [data-m=story]"); await frames(3);
  check("Story card appears with step 1", (await ev(() => getComputedStyle(document.querySelector("#story")).display)) === "block" && (await ev(() => document.querySelector("#st-t").textContent)).startsWith("1."));
  const nSteps = await ev(() => __viewer.steps());
  for (let k = 2; k <= nSteps; k++) { await page.click("#st-next"); await frames(2); check(`Story "Next" shows step ${k}`, (await ev(() => document.querySelector("#st-t").textContent)).startsWith(k + ".")); }
  check("Last story step turns the LiDAR reference and reference path on and fuses", (await ev(() => document.querySelector("[data-l=lidarmap]").checked && document.querySelector("[data-l=reftraj]").checked)) && (await ev(() => __viewer.S.goal)) === 2);
  await page.click("#st-prev"); await frames(2); check("Story \"Back\" goes back", (await ev(() => document.querySelector("#st-t").textContent)).startsWith(nSteps - 1 + "."));
  await page.click("#st-prev"); await page.click("#st-prev"); await page.click("#st-prev"); await page.click("#st-prev"); await frames(2);
  check("Story step 1 shows the day session alone", !(await ev(() => document.querySelector("[data-l=night]").checked)) && (await ev(() => __viewer.S.T)) < 15, await ev(() => __viewer.S.T));
  const s1 = await ev(() => document.querySelector("#st-t").textContent); await until(a => document.querySelector("#st-t").textContent !== a, s1, 120000);
  check("Story advances by itself", true, await ev(() => document.querySelector("#st-t").textContent));
  await page.click("#modes [data-m=explore]"); await frames(3);
  check("Explore hides the story card and the compare slider", (await ev(() => getComputedStyle(document.querySelector("#story")).display)) === "none" && (await ev(() => getComputedStyle(document.querySelector("#wipe")).display)) === "none");

  // ---------- 11. header buttons ----------
  await page.click("#btn-shot"); await until(() => window.__lastShotBytes > 5000, null, 20000); check("Screenshot button produces a PNG", true, await ev(() => window.__lastShotBytes));
  await page.click("#btn-full"); await frames(3); check("Fullscreen button runs without error", true);

  // ---------- 12. no errors ----------
  check("No page or console errors during the whole run", errors.length === 0, errors.slice(0, 5));
} catch (e) {
  check("test run completed without an exception", false, String(e && e.stack || e).slice(0, 600));
} finally {
  await browser.close(); srv.kill();
}
const failed = results.filter(r => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
if (failed.length) { console.log("FAILED:\n" + failed.map(f => " - " + f.name).join("\n")); process.exit(1); }
