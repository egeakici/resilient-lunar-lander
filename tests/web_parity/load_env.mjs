// Load the browser modules of docs/js in Node: planck.js (UMD) becomes a global first.
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
export const ROOT = path.resolve(here, "..", "..");
const require = createRequire(import.meta.url);
globalThis.planck = require(path.join(ROOT, "docs", "vendor", "planck.min.js"));

/** Import a module from docs/js by relative path, e.g. "env/lunarLander.js". */
export function importDocs(relative) {
  return import(pathToFileURL(path.join(ROOT, "docs", "js", relative)).href);
}
