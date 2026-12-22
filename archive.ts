import { randomUUID } from "node:crypto";
import { chmodSync, closeSync, fchmodSync, mkdirSync, openSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";

export function archivePath(sessionId: string): string {
    return join(getAgentDir(), "decision-compaction", `${sessionId.replace(/[^\w.-]/g, "_")}.txt`);
}

/** Replaces the archive of a session as a whole and returns its path. */
export function writeArchive(sessionId: string, text: string): string {
    const path = archivePath(sessionId);
    const dir = dirname(path);
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    if (process.platform !== "win32") chmodSync(dir, 0o700);
    const temp = join(dir, `${randomUUID()}.tmp`);
    const fd = openSync(temp, "wx", 0o600);
    try {
        try {
            if (process.platform !== "win32") fchmodSync(fd, 0o600);
            writeFileSync(fd, text);
        } finally {
            closeSync(fd);
        }
        renameSync(temp, path);
    } catch (error) {
        rmSync(temp, { force: true });
        throw error;
    }
    return path;
}
