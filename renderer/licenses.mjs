// Collects the licenses of the packages bundled into src/studio/spessa.mjs.
import { readFileSync, writeFileSync } from "node:fs";

const text = ["spessasynth_core", "stb-vorbis", "fflate"].map(name => {
    const { version, license } = JSON.parse(readFileSync(`node_modules/${name}/package.json`));
    return `${name} ${version} (${license})\n\n${readFileSync(`node_modules/${name}/LICENSE`, "utf8").trim()}\n`;
});
writeFileSync("src/studio/spessa.LICENSES.txt", text.join(`\n${"=".repeat(80)}\n\n`));
