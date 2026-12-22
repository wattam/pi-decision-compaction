import { lstat, mkdir, readFile, readlink, realpath, symlink, unlink } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const manifest = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
const install = resolve(root, "..", "..", "install");
const releases = join(install, "releases");

async function hostNodeModules() {
    if (process.env.PI_HOST_NODE_MODULES) return resolve(process.env.PI_HOST_NODE_MODULES);
    const versionFile = join(install, "current-version");
    const version = (await readFile(versionFile, "utf8").catch(() => "")).trim();
    if (!version) throw new Error(`Cannot read ${versionFile}. Set PI_HOST_NODE_MODULES to the Pi release's node_modules directory.`);
    return join(releases, version, "node_modules");
}

const host = await hostNodeModules();
for (const name of Object.keys(manifest.peerDependencies)) {
    const source = join(host, name);
    const target = await realpath(source).catch((cause) => { throw new Error(`Cannot resolve Pi host package: ${source}`, { cause }); });
    const local = join(root, "node_modules", name);
    const stat = await lstat(local).catch((error) => {
        if (error.code !== "ENOENT") throw error;
    });
    if (stat) {
        if (!stat.isSymbolicLink()) throw new Error(`Refusing to overwrite ${local}`);
        const current = resolve(dirname(local), await readlink(local));
        if (current === target) continue;
        if (!current.startsWith(releases + sep)) throw new Error(`Refusing to replace non-managed link: ${local}`);
        await unlink(local);
    }
    await mkdir(dirname(local), { recursive: true });
    await symlink(target, local, "junction");
}
