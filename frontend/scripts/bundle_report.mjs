import fs from "node:fs";
import path from "node:path";

const distDir = path.resolve(import.meta.dirname, "..", "dist", "assets");
const maxMainKb = Number(process.env.BUNDLE_MAIN_MAX_KB ?? "500");
const maxChunkKb = Number(process.env.BUNDLE_CHUNK_MAX_KB ?? "1250");

if (!fs.existsSync(distDir)) {
  console.error(`ERROR: ${distDir} missing. Run 'npm run build' first.`);
  process.exit(1);
}

const files = fs
  .readdirSync(distDir)
  .filter((f) => f.endsWith(".js") || f.endsWith(".css"))
  .map((file) => {
    const stat = fs.statSync(path.join(distDir, file));
    return { file, kb: stat.size / 1024 };
  })
  .sort((a, b) => b.kb - a.kb);

console.log("=== Frontend Bundle Size Report ===");
let failed = false;
for (const { file, kb } of files) {
  const isEntry = file.startsWith("index-") && file.endsWith(".js");
  const limit = isEntry ? maxMainKb : file.endsWith(".js") ? maxChunkKb : 100;
  const status = kb <= limit ? "OK" : "OVER_BUDGET";
  if (kb > limit) failed = true;
  console.log(`  ${status.padEnd(11)} ${kb.toFixed(2).padStart(8)} kB  (limit ${limit} kB)  ${file}`);
}

const totalJsKb = files.filter((f) => f.file.endsWith(".js")).reduce((s, f) => s + f.kb, 0);
console.log(`Total JS across ${files.filter((f) => f.file.endsWith(".js")).length} code-split chunks: ${totalJsKb.toFixed(2)} kB`);
if (failed) {
  console.error("Bundle budget exceeded.");
  process.exit(1);
}
