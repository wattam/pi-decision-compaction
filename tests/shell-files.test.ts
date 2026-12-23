import assert from "node:assert/strict";
import test from "node:test";
import { shellFiles } from "../shell-files.ts";

type Case = [command: string, read?: string[], modified?: string[]];

/** Each case is a command, the files that it reads and the files that it modifies. `succeeded` tells whether the commands returned 0. */
function check(cases: Case[], succeeded: boolean = false): void {
    for (const [command, read = [], modified = []] of cases) assert.deepEqual(shellFiles(command, succeeded), { read, modified }, command);
}

test("readers take their operands and not their options", (): void => {
    check([
        ["cat -n a.ts 'b c.ts' - | head -5", ["a.ts", "b c.ts"]],
        ["head -n 5 a.ts; head -c100 b.ts; head -20 c.ts", ["a.ts", "b.ts", "c.ts"]],
        ["tail -n +5 a.ts; tail +5 b.ts; tail --lines 3 c.ts", ["a.ts", "b.ts", "c.ts"]],
        ["nl -ba a.ts; nl -b a b.ts", ["a.ts", "b.ts"]],
        ["cat -- -odd.ts; cat < in.txt", ["-odd.ts", "in.txt"]],
        ["LC_ALL=C cat a\\ b.ts # c.ts", ["a b.ts"]],
        ["grep cat a.ts; echo cat b.ts; ssh host cat c.ts; xargs cat d.ts"],
    ]);
});

test("sed reads its operands, or modifies them in place", (): void => {
    check([
        ["sed -n '1,5p;9p' a.ts b.ts", ["a.ts", "b.ts"]],
        ["sed -ne 1p -e 2p a.ts; sed -f script b.ts", ["a.ts", "b.ts"]],
        ["sed -i 's/a/b/' a.ts; sed -i.bak -E 's/a/b/' b.ts; sed -Ei -e 's/a/b/' c.ts", [], ["a.ts", "b.ts", "c.ts"]],
        ["sed -i '' 's/a/b/' a.ts; sed --in-place 's/a/b/' b.ts", [], ["a.ts", "b.ts"]],
        ["sed -n \"$from,${to}p\" a.ts; sed $options 's/a/b/' b.ts", ["a.ts"]],
    ]);
});

test("redirections and tee modify their targets", (): void => {
    check([
        ["echo a > a.txt; echo b >>b.txt; npm test &> c.log; npm test 2>d.log; echo x >| e.txt", [], ["a.txt", "b.txt", "c.log", "d.log", "e.txt"]],
        ["npm test > a.log 2>&1; echo error >&2; cat < /dev/null > /dev/stderr", [], ["a.log"]],
        ["npm test | tee -a a.log b.log | tail -5", [], ["a.log", "b.log"]],
        ["{ echo a; echo b; } > a.txt; for i in 1 2; do echo $i; done > b.txt; (echo c) > c.txt", [], ["a.txt", "b.txt", "c.txt"]],
        ["[[ a > b ]] && echo; [[ a && b > c ]]; echo $((a > b)); (( a > b ))"],
        ["echo 'a > b' \"c > d\" e\\>f"],
    ]);
});

test("heredoc bodies are not commands", (): void => {
    check([
        ["cat > a.ts <<'EOF'\ncat no.ts > \"no\nEOF\ncat b.ts", ["b.ts"], ["a.ts"]],
        ["cat <<-E > a.ts\n\tcat no.ts\n\tE\ncat b.ts", ["b.ts"], ["a.ts"]],
        ["cat <<A <<B\ncat no.ts\nA\ncat no.ts\nB\ncat b.ts; cat <<< no.ts", ["b.ts"]],
        ["git commit -m \"$(cat <<'E'\nIt's ) > no\nE\n)\"; cat a.ts", ["a.ts"]],
    ]);
});

test("removed and moved files are modified, but directories are not taken", (): void => {
    check([
        ["rm a.ts -f b.ts; rm -rf dist", [], ["a.ts", "b.ts"]],
        ["mv a.ts b.ts; mv c.ts d.ts lib; mv e.ts sub/", [], ["a.ts", "b.ts", "c.ts", "lib/c.ts", "d.ts", "lib/d.ts", "e.ts", "sub/e.ts"]],
        ["cp a.ts b.ts; cp c.ts lib/; cp -r src.old src.new; mv old new; cp -t lib d.ts", [], ["b.ts", "lib/c.ts"]],
        ["mv a.ts target", [], ["a.ts"]],
        ["cp *.ts lib.d", [], []],
    ]);
});

test("a file that the same command creates and removes or renames is temporary", (): void => {
    check([
        ["cat > t.mjs <<'E'\nx\nE\ncat t.mjs; node t.mjs; rm t.mjs"],
        ["jq . a.json > tmp; mv tmp a.json", [], ["a.json"]],
        ["echo a > t.md; echo b >> t.md; rm t.md"],
    ]);
});

test("an appended file is not temporary, because it can exist before", (): void => {
    for (const append of ["echo x >> notes.md", "npm test &>> notes.md", "echo x | tee -a notes.md", "echo x | tee -ia notes.md", "echo x | tee --append notes.md"]) {
        check([
            [`${append}; rm notes.md`, [], ["notes.md"]],
            [`${append}; mv notes.md old.md`, [], ["notes.md", "old.md"]],
        ]);
    }
});

test("words that the shell expands are not paths", (): void => {
    check([
        ["cat $file \"$dir/a.ts\" *.ts src/[ab].ts {a,b}.ts $(ls) `ls` <(ls) $'a.ts' ~user/a.ts '~/a.ts' real.ts", ["real.ts"]],
        ["cat 'a$b.ts' \"c\\$d.ts\" e$ '*.ts'", ["a$b.ts", "c$d.ts", "e$", "*.ts"]],
        ["echo x > \"$out\"; files=(a.ts b.ts); cat c.ts", ["c.ts"]],
        ["cat 'a\nb.ts' src/ . ''"],
    ]);
});

test("device files and temporary files are not taken", (): void => {
    check([
        ["cat /dev/stdin /tmp/a.ts /proc/1/maps /var/tmp/a /private/tmp/a; cd /tmp/work; cat a.ts > b.ts; cat ../../home/a.ts", ["/home/a.ts"]],
        ["cat /tmpfiles/a.ts", ["/tmpfiles/a.ts"]],
    ]);
});

test("relative paths follow cd while the directory is known", (): void => {
    check([
        ["cd src && cat a.ts; cd ../lib\ncat ./b.ts ~/c.ts /etc/hosts", ["src/a.ts", "lib/b.ts", "~/c.ts", "/etc/hosts"]],
        ["cd ~/work; cat a.ts; cd; cat b.ts", ["~/work/a.ts", "~/b.ts"]],
        ["(cd src; cat a.ts); cat b.ts", ["src/a.ts", "b.ts"]],
        ["cd src || exit 1; cat a.ts", ["src/a.ts"]],
        ...["cd \"$dir\"", "cd -", "pushd src", "source env.sh", "true || cd src", "test -d src && cd src", "if true; then cd src; fi", "cd src &", "echo | cd src"]
            .map((move: string): Case => [`${move}\ncat a.ts /etc/hosts`, ["/etc/hosts"]]),
        ["cd \"$dir\"; cd /etc; cat hosts", ["/etc/hosts"]],
    ]);
});

test("commands that perhaps do not run are not taken", (): void => {
    check([
        ["cat a.ts || cat b.ts; cat c.ts", ["a.ts", "c.ts"]],
        ["cat a.ts ||\ncat b.ts", ["a.ts"]],
        ["[ -f a.ts ] && cat a.ts; ! test -f b.ts && (rm b.ts)"],
        ["if true; then cat a.ts; else rm b.ts; fi; cat c.ts", ["c.ts"]],
        ["while read -r x; do if x; then cat a.ts; fi; cat b.ts; done; cat c.ts", ["c.ts"]],
        ["case x in a) cat a.ts;; (b) cat b.ts;; esac; cat c.ts", ["c.ts"]],
        ["f() { cat a.ts; }; function g { cat b.ts; }; h() (cat d.ts); cat c.ts", ["c.ts"]],
        ["cat a.ts 2>/dev/null; rm b.ts &>/dev/null; cat c.ts >/dev/null", ["c.ts"]],
    ]);
});

test("commands after && are taken only if the ones before surely succeeded", (): void => {
    const uncertain: Case[] = [
        ["npm test && rm a.ts; echo done"],
        ["grep -q x a.ts && sed -i s/x/y/ a.ts\ncat b.ts", ["b.ts"]],
        ["npm test && rm a.ts || echo failed"],
        ["npm test && rm a.ts &"],
        ["npm test && { echo; } > a.ts; cat b.ts", ["b.ts"]],
        ["(npm test && rm a.ts); cat b.ts", ["b.ts"]],
        ["cd lib 2>/dev/null && cat a.ts; cat /etc/hosts", ["/etc/hosts"]],
    ];
    check(uncertain);
    check(uncertain, true);
    const lastChain: Case[] = [
        ["npm test && rm a.ts", [], ["a.ts"]],
        ["echo start; npm test && rm a.ts; # done\n\n", [], ["a.ts"]],
        ["npm test &&\n    cat a.ts | tee b.ts && (rm c.ts)", ["a.ts"], ["b.ts", "c.ts"]],
        ["npm test && for i in 1 2; do echo; done > a.ts", [], ["a.ts"]],
        ["[ -f a.ts ] && cat a.ts", ["a.ts"]],
    ];
    check(lastChain, true);
    check(lastChain.map(([command]: Case): [string] => [command]));
});

test("a command that cannot be parsed gives no files", (): void => {
    for (const end of ["'", "\"", "`", "$(", "${", "$((", "$'", "(", ")", "if true", ">", "f(x)", "\"$(cat 'x)\"", "(".repeat(100_000)]) check([[`cat a.ts; ${end}`]]);
    check([["", [], []], ["cat a.ts \\", ["a.ts"]], ["cat a.ts\f\u00a0\u0000"]]);
});
