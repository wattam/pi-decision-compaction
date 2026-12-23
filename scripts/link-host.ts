import type { Stats } from "node:fs";
import { lstat, mkdir, readFile, readlink, realpath, symlink, unlink } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root: string = fileURLToPath(new URL("../", import.meta.url));
const manifest: { peerDependencies: Record<string, string> } = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
const install: string = resolve(root, "..", "..", "install");
const releases: string = join(install, "releases");

async function hostNodeModules(): Promise<string> {
    if (process.env.PI_HOST_NODE_MODULES) return resolve(process.env.PI_HOST_NODE_MODULES);
    const versionFile: string = join(install, "current-version");
    const version: string = (await readFile(versionFile, "utf8").catch((): string => "")).trim();
    if (!version) throw new Error(`Cannot read ${versionFile}. Set PI_HOST_NODE_MODULES to the Pi release's node_modules directory.`);
    return join(releases, version, "node_modules");
}

const host: string = await hostNodeModules();
for (const name of Object.keys(manifest.peerDependencies)) {
    const source: string = join(host, name);
    const target: string = await realpath(source).catch((cause: unknown): never => { throw new Error(`Cannot resolve Pi host package: ${source}`, { cause }); });
    const local: string = join(root, "node_modules", name);
    const stat: Stats | undefined = await lstat(local).catch((error: NodeJS.ErrnoException): undefined => {
        if (error.code !== "ENOENT") throw error;
    });
    if (stat) {
        if (!stat.isSymbolicLink()) throw new Error(`Refusing to overwrite ${local}`);
        const current: string = resolve(dirname(local), await readlink(local));
        if (current === target) continue;
        if (!current.startsWith(releases + sep)) throw new Error(`Refusing to replace non-managed link: ${local}`);
        await unlink(local);
    }
    await mkdir(dirname(local), { recursive: true });
    await symlink(target, local, "junction");
}
