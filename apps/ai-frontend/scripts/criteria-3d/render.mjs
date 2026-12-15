// Dựng khung hình bằng Chromium headless: phục vụ scene.html + three từ node_modules, gọi renderFrame từng khung, lưu PNG.
// node render.mjs <outDir> <frames> [mode,...]   (frames nhỏ = xem thử). In số khung va chạm tay / kẹp với kệ (phải bằng 0).
// Mã hoá: ffmpeg -framerate 30 -i <outDir>/<mode>/f_%03d.png -c:v libvpx-vp9 -b:v 0 -crf 36 -pix_fmt yuv420p clip-crit-N-<mode>.webm
//         (và libx264 -crf 24 cho .mp4), poster: cwebp -q 80 một khung giữa -o clip-crit-N-<mode>-poster.webp
import fs from "node:fs";
import path from "node:path";
// Playwright không nằm trong dự án: cài vào thư mục tạm (npm i --prefix /tmp/pw playwright) rồi trỏ PLAYWRIGHT=/tmp/pw.
const { chromium } = await import(`${process.env.PLAYWRIGHT ?? "/tmp/pw"}/node_modules/playwright/index.mjs`);
const HERE = path.dirname(new URL(import.meta.url).pathname);
const THREE = path.resolve(HERE, "../../node_modules/three");
const [out, nArg, modesArg] = process.argv.slice(2);
const N = Number(nArg || 144), MODES = (modesArg || "first-try,collateral,jetson,handoff").split(",");
const b = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const p = await b.newPage({ viewport: { width: 960, height: 600 } });
p.on("console", (m) => m.type() === "error" && console.log("console:", m.text()));
p.on("pageerror", (e) => console.log("pageerror:", e.message));
await p.route("http://local/**", (r) => {
  const u = new URL(r.request().url()).pathname;
  const f = u === "/" ? path.join(HERE, "scene.html") : u.startsWith("/three/") ? path.join(THREE, u.slice(7)) : null;
  if (!f || !fs.existsSync(f)) return r.fulfill({ status: 404, body: "nf" });
  r.fulfill({ body: fs.readFileSync(f), contentType: f.endsWith(".js") ? "application/javascript" : "text/html" });
});
await p.goto("http://local/");
await p.waitForFunction(() => window.ready === true, null, { timeout: 60000 });
const hits = {};
for (const mode of MODES) {
  fs.mkdirSync(path.join(out, mode), { recursive: true });
  for (let i = 0; i < N; i++) {
    const col = await p.evaluate(([m, u]) => window.renderFrame(m, u), [mode, i / N]);
    if (col.length) (hits[mode] ??= []).push(`${i}:${col.join("+")}`);
    const buf = await (await p.$("canvas")).screenshot();
    fs.writeFileSync(path.join(out, mode, `f_${String(i).padStart(3, "0")}.png`), buf);
  }
  console.log(mode, "frames", N, "collisions", hits[mode]?.length ?? 0, (hits[mode] ?? []).slice(0, 6).join(" "));
}
await b.close();
