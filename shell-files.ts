import { posix } from "node:path";

export interface ShellFiles {
    read: string[];
    modified: string[];
}

interface Word {
    text: string;
    /** The shell passes exactly `text`: no expansion, substitution or glob. A leading `~/` is kept as it is. */
    literal: boolean;
    /** An unquoted expansion, which can become no word or several words. */
    splits: boolean;
}

interface Command {
    words: Word[];
    reads: Word[];
    writes: Word[];
    appends: Word[];
    /** Its error messages go to /dev/null, which usually means that its files may not exist. */
    quiet: boolean;
}

/** Device files and temporary files. */
const IGNORED_PATH = /^\/(?:dev|proc|(?:private\/)?(?:tmp|var\/tmp|var\/folders))(?:\/|$)/;
const FILE_EXTENSION = /[^/]\.[A-Za-z]\w*$/;
const ASSIGNMENT = /^\w+\+?=/;
const OPENERS = new Map([["if", "fi"], ["for", "done"], ["while", "done"], ["until", "done"], ["select", "done"], ["case", "esac"], ["{", "}"]]);
/** Openers and separators that another command follows directly. */
const COMMAND_FOLLOWS = new Set(["if", "while", "until", "{", "then", "else", "elif", "do", "!"]);
/** Commands that can change the directory in ways that are not followed here. */
const MOVES = new Set(["pushd", "popd", "source", ".", "eval"]);
/** The short options of each reader that take a value. */
const READERS = new Map([["cat", ""], ["head", "nc"], ["tail", "ncs"], ["nl", "bdfhilnsvw"]]);

/**
 * Finds the files that a bash command reads or modifies. A wrong path is worse than a missing one, so it takes only literal paths of commands that surely
 * run, and nothing from a command that it cannot parse. Relative paths follow `cd`, and start at the directory in which the command runs. `succeeded` says
 * that the whole command returned 0, which proves that all commands of its last `&&` chain ran.
 */
export function shellFiles(command: string, succeeded: boolean): ShellFiles {
    try {
        let parser = new ShellParser(command);
        parser.parse(false);
        if (succeeded) {
            parser = new ShellParser(command, parser.lastChain);
            parser.parse(false);
        }
        return { read: [...parser.read], modified: [...parser.modified] };
    } catch {
        return { read: [], modified: [] };
    }
}

class ShellParser {
    readonly read = new Set<string>();
    readonly modified = new Set<string>();
    /** Where the last top-level chain starts, whose exit status is that of the source. A chain is a list of commands joined by `&&` and `|`. */
    lastChain = 0;
    private readonly source: string;
    /** The start of the top-level chain whose commands all ran. */
    private readonly provenChain: number | undefined;
    private position = 0;
    /** The current directory. Empty is the initial one and undefined is an unknown one. */
    private directory: string | undefined = "";
    /** Greater than 0 inside a substitution, whose commands are only skipped. */
    private substitutions = 0;
    private heredocs: { delimiter: string; stripTabs: boolean }[] = [];
    private readonly created = new Set<string>();

    constructor(source: string, provenChain?: number) {
        this.source = source;
        this.provenChain = provenChain;
    }

    /** Parses commands up to the end of the source, or past the closing parenthesis of a subshell or substitution. */
    parse(nested: boolean): void {
        const closers: string[] = [];
        let command = emptyCommand();
        let before = "";
        /** The command runs only if an earlier one fails, or if one succeeds that perhaps did not. */
        let conditional = false;
        let chainStart = this.position;

        const finish = (after: string): void => {
            const compound = trackCompound(command, closers);
            if (this.substitutions === 0) this.run(command, conditional || compound || closers.length > 0, before === "|" || after === "|" || after === "&");
            // Separators inside a compound command do not end the list that it belongs to.
            if (closers.length === 0) {
                const proven = !nested && chainStart === this.provenChain;
                // Later paths follow `cd` anyway, as if it always succeeds.
                const followed = command.words[0]?.text === "cd" && !command.quiet;
                if (after === "||" || (after === "&&" && !proven && !followed)) conditional = true;
                else if (after !== "&&" && after !== "|") conditional = false;
                if (after !== "&&" && after !== "|") chainStart = this.position;
                // The exit status of a background chain is lost.
                if (after === "&" && !nested) this.lastChain = chainStart;
            }
            command = emptyCommand();
            before = after;
        };

        while (this.position < this.source.length) {
            const rest = this.source.slice(this.position, this.position + 3);
            const char = rest[0];
            if (!nested && !/^(?:[\s#]|\\\n)/.test(rest)) this.lastChain = chainStart;
            if (char === " " || char === "\t" || char === "\r") this.position++;
            else if (rest.startsWith("\\\n")) this.position += 2;
            else if (char === "#") this.skipLine();
            else if (char === "\n") {
                this.position++;
                // A line break after an operator does not end the list.
                if (command.words.length > 0 || command.reads.length > 0 || command.writes.length > 0 || command.appends.length > 0 || !["&&", "||", "|"].includes(before)) finish("\n");
                this.skipHeredocs();
            } else if (rest.startsWith("((")) {
                this.skipParentheses();
                command.words.push({ text: "((", literal: false, splits: false });
            } else if (char === "(") {
                this.position++;
                if (command.words.length > 0) {
                    // A function definition. Its body is a compound command.
                    this.skipBlanks();
                    this.expect(")");
                    command.words = [];
                    conditional = true;
                    continue;
                }
                const { directory } = this;
                const skipped = conditional || closers.length > 0;
                if (skipped) this.substitutions++;
                this.parse(true);
                if (skipped) this.substitutions--;
                this.directory = directory;
            } else if (char === ")") {
                this.position++;
                if (closers.at(-1) === "esac") {
                    command.words = [];
                    continue;
                }
                finish(")");
                if (!nested || closers.length > 0) throw new Error("Unexpected parenthesis");
                return;
            } else if (/^(?:[<>]|&>|\d+[<>])/.test(rest) && !/^[<>]\(/.test(rest)) this.redirection(command);
            else if (char === ";" || char === "&" || char === "|") {
                const operator = /^(?:&&|\|\||\|&|;;&|;;|;&|[;&|])/.exec(rest)![0];
                this.position += operator.length;
                finish(operator === "|&" ? "|" : operator);
            } else {
                command.words.push(this.word());
                // The patterns of `case x in` follow without a separator.
                if (command.words.at(-1)?.text === "in" && command.words.at(-3)?.text === "case") finish("\n");
            }
        }
        if (nested) throw new Error("Unclosed parenthesis");
        finish("");
        if (closers.length > 0) throw new Error("Unclosed compound command");
    }

    private expect(char: string): void {
        if (this.source[this.position] !== char) throw new Error(`Expected ${char}`);
        this.position++;
    }

    private skipBlanks(): void {
        while (this.source[this.position] === " " || this.source[this.position] === "\t") this.position++;
    }

    private skipLine(): void {
        const end = this.source.indexOf("\n", this.position);
        this.position = end === -1 ? this.source.length : end;
    }

    private skipHeredocs(): void {
        for (const { delimiter, stripTabs } of this.heredocs.splice(0)) {
            for (let line: string | undefined; line !== delimiter && this.position < this.source.length;) {
                const start = this.position;
                this.skipLine();
                line = this.source.slice(start, this.position);
                if (stripTabs) line = line.replace(/^\t+/, "");
                this.position++;
            }
        }
    }

    /** Skips an arithmetic expression or array, with its outer parentheses. */
    private skipParentheses(): void {
        this.expect("(");
        while (this.source[this.position] !== ")") {
            if (this.source[this.position] === "(") this.skipParentheses();
            else this.skipElement();
        }
        this.position++;
    }

    /** Skips one character, quoted string or expansion. */
    private skipElement(): void {
        const char = this.source[this.position];
        if (char === undefined) throw new Error("Unexpected end");
        if (char === "\\") this.position += 2;
        else if (char === "'") this.singleQuoted();
        else if (char === "\"") this.doubleQuoted();
        else if (char === "$" || char === "`") this.expansion();
        else this.position++;
    }

    private singleQuoted(): string {
        const start = this.position + 1;
        const end = this.source.indexOf("'", start);
        if (end === -1) throw new Error("Unclosed quote");
        this.position = end + 1;
        return this.source.slice(start, end);
    }

    private doubleQuoted(): { text: string; literal: boolean } {
        this.position++;
        let text = "";
        let literal = true;
        while (this.source[this.position] !== "\"") {
            const char = this.source[this.position];
            if (char === undefined) throw new Error("Unclosed quote");
            if (char === "\\") {
                const next = this.source[this.position + 1] ?? "";
                if (next !== "\n") text += "$`\"\\".includes(next) ? next : char + next;
                this.position += 2;
            } else if (char === "$" || char === "`") {
                if (this.expansion()) literal = false;
                else text += char;
            } else {
                text += char;
                this.position++;
            }
        }
        this.position++;
        return { text, literal };
    }

    /** Skips the expansion that starts here. Returns false for a plain dollar sign. */
    private expansion(): boolean {
        const rest = this.source.slice(this.position, this.position + 3);
        this.position++;
        if (rest[0] === "`") {
            while (this.source[this.position] !== "`") {
                if (this.position >= this.source.length) throw new Error("Unclosed substitution");
                this.position += this.source[this.position] === "\\" ? 2 : 1;
            }
            this.position++;
        } else if (rest === "$((") this.skipParentheses();
        else if (rest[1] === "(") {
            this.position++;
            this.substitution();
        } else if (rest[1] === "{") {
            while (this.source[this.position] !== "}") this.skipElement();
            this.position++;
        } else if (/[\w@*#?$!-]/.test(rest[1] ?? "")) {
            this.position++;
            if (/\w/.test(rest[1]!)) while (/\w/.test(this.source[this.position] ?? "")) this.position++;
        } else return false;
        return true;
    }

    private substitution(): void {
        const outer = this.heredocs;
        this.heredocs = [];
        this.substitutions++;
        this.parse(true);
        this.substitutions--;
        this.heredocs = outer;
    }

    private word(): Word {
        const start = this.position;
        const word: Word = { text: "", literal: true, splits: false };
        while (this.position < this.source.length) {
            const char = this.source[this.position]!;
            const next = this.source[this.position + 1];
            if ((char === "<" || char === ">") && next === "(") {
                this.position += 2;
                this.substitution();
                word.literal = false;
            } else if (char === "(" && word.text.endsWith("=")) {
                this.skipParentheses();
                word.literal = false;
            } else if (/[ \t\r\n;&|<>()]/.test(char)) break;
            else if (char === "\\") {
                if (next !== "\n") word.text += next ?? "";
                this.position += 2;
            } else if (char === "'") word.text += this.singleQuoted();
            else if (char === "\"") {
                const { text, literal } = this.doubleQuoted();
                word.text += text;
                word.literal &&= literal;
            } else if (char === "$" && next === "'") {
                this.position += 2;
                while (this.source[this.position] !== "'") {
                    if (this.position >= this.source.length) throw new Error("Unclosed quote");
                    this.position += this.source[this.position] === "\\" ? 2 : 1;
                }
                this.position++;
                word.literal = false;
            } else if (char === "$" || char === "`") {
                if (this.expansion()) {
                    word.literal = false;
                    word.splits = true;
                } else word.text += char;
            } else {
                if ("*?[{".includes(char)) word.literal = false;
                word.text += char;
                this.position++;
            }
        }
        // Only an unquoted `~/` is the home directory.
        if (word.text.startsWith("~") && !/^~(?:$|[/\s;&|<>()])/.test(this.source.slice(start, start + 2))) word.literal = false;
        return word;
    }

    private redirection(command: Command): void {
        const descriptor = /^\d*/.exec(this.source.slice(this.position, this.position + 3))![0];
        this.position += descriptor.length;
        const operator = /^(?:&>>|&>|<<<|<<-|<<|<>|<&|>>|>&|>\||[<>])/.exec(this.source.slice(this.position, this.position + 3))![0];
        this.position += operator.length;
        this.skipBlanks();
        const start = this.position;
        const target = this.word();
        if (this.position === start) throw new Error("Expected a redirection target");
        if (operator === "<<" || operator === "<<-") this.heredocs.push({ delimiter: target.text, stripTabs: operator === "<<-" });
        else if (operator === "<") command.reads.push(target);
        else if (target.text === "/dev/null" && (descriptor === "2" || operator.startsWith("&"))) command.quiet = true;
        else if (operator.endsWith(">>")) command.appends.push(target);
        else if (operator === ">&" ? !/^(?:\d*-?)$/.test(target.text) : operator.includes(">")) command.writes.push(target);
    }

    /** Applies a complete command. A command that perhaps does not run only makes the directory unknown. */
    private run({ words, reads, writes, appends, quiet }: Command, uncertain: boolean, subshell: boolean): void {
        const [name, ...args] = words.slice(words.findIndex(({ text }) => !ASSIGNMENT.test(text)));
        // `[[ a > b ]]` is a comparison, and its operators split it into several commands here.
        const comparison = words.some(({ text }) => text === "[[" || text === "]]");
        if (!uncertain && !comparison) {
            for (const word of reads) this.add(this.read, word);
            for (const word of writes) this.create(word);
            for (const word of appends) this.add(this.modified, word);
            if (name?.literal && !quiet) this.addArguments(name.text, args);
        }
        if (name?.text === "cd") this.directory = uncertain || subshell ? undefined : this.changed(args);
        else if (name && MOVES.has(name.text)) this.directory = undefined;
    }

    private changed(args: Word[]): string | undefined {
        const [target, extra] = args[0]?.text === "--" ? args.slice(1) : args;
        if (!target) return "~";
        if (extra || !target.literal || target.text === "" || target.text.startsWith("-")) return undefined;
        return this.resolve(target.text);
    }

    private resolve(path: string): string | undefined {
        if (/^[/~]/.test(path)) return posix.normalize(path);
        return this.directory === undefined ? undefined : posix.join(this.directory, path);
    }

    private add(files: Set<string>, { text, literal }: Word): string | undefined {
        if (!literal || text === "" || /[\p{Cc}]/u.test(text) || /(?:^|\/)\.{0,2}$/.test(text)) return undefined;
        const path = this.resolve(text);
        if (path === undefined || IGNORED_PATH.test(path)) return undefined;
        files.add(path);
        return path;
    }

    private create(word: Word): void {
        const path = this.add(this.modified, word);
        if (path !== undefined) this.created.add(path);
    }

    private addArguments(name: string, args: Word[]): void {
        const valueOptions = READERS.get(name);
        if (valueOptions !== undefined) {
            const { operands } = parseOptions(args, valueOptions);
            for (const word of operands) if (word.text !== "-" && !(name === "tail" && word.text.startsWith("+"))) this.add(this.read, word);
        } else if (name === "sed") this.addSed(args);
        else if (name === "tee") this.addTee(args);
        else if (name === "rm") this.addRemoved(args);
        else if (name === "mv" || name === "cp") this.addMoved(name, args);
    }

    /** An appended file usually exists before, so it is not taken as created. */
    private addTee(args: Word[]): void {
        const { options, operands } = parseOptions(args, "");
        const append = options.some((option) => option === "a" || option === "--append");
        for (const word of operands) {
            if (append) this.add(this.modified, word);
            else this.create(word);
        }
    }

    private addSed(args: Word[]): void {
        const { options, operands } = parseOptions(args, "efl", "i");
        const inPlace = options.some((option) => option === "i" || option.startsWith("--in-place"));
        if (!options.some((option) => option === "e" || option === "f" || /^--(?:expression|file)/.test(option))) {
            // BSD sed takes the backup suffix of `-i` as a separate and usually empty word.
            if (inPlace && operands[0]?.literal && operands[0].text === "") operands.shift();
            // The script can be a different word than it seems if this one expands to nothing or to an option.
            if (operands.shift()?.splits) return;
        }
        for (const word of operands) if (word.text !== "-") this.add(inPlace ? this.modified : this.read, word);
    }

    /** Drops a file that the same command created and then removed or renamed. */
    private dropCreated(path: string): void {
        if (!this.created.delete(path)) return;
        this.modified.delete(path);
        this.read.delete(path);
    }

    /** Skips recursive removal, whose targets are directories. */
    private addRemoved(args: Word[]): void {
        const { options, operands } = parseOptions(args, "");
        if (options.some((option) => !"fiIv".includes(option))) return;
        for (const word of operands) {
            const path = this.add(this.modified, word);
            if (path !== undefined) this.dropCreated(path);
        }
    }

    /** Takes only sources that this command created or that have a file extension, because others can be directories. The same holds for a target without a final slash. */
    private addMoved(name: string, args: Word[]): void {
        const { options, operands } = parseOptions(args, "");
        const target = operands.pop();
        if (!target || options.some((option) => !"fpvT".includes(option))) return;
        const single = operands.length === 1 && !operands[0]!.splits;
        for (const source of operands) {
            if (!source.literal || !(FILE_EXTENSION.test(source.text) || this.created.has(this.resolve(source.text) ?? ""))) continue;
            const path = name === "mv" ? this.add(this.modified, source) : undefined;
            if (path !== undefined) this.dropCreated(path);
            if (!single || /(?:^|\/)\.{0,2}$/.test(target.text)) this.create({ ...target, text: `${target.text}/${posix.basename(source.text)}` });
            else if (FILE_EXTENSION.test(target.text)) this.create(target);
        }
    }
}

function emptyCommand(): Command {
    return { words: [], reads: [], writes: [], appends: [], quiet: false };
}

/** Updates the open compound commands and removes the leading keywords. Returns whether the command belongs to one that this command closes or opens. */
function trackCompound(command: Command, closers: string[]): boolean {
    const { words } = command;
    let inside = false;
    while (words[0]?.literal || words[0]?.text === "{") {
        const { text } = words[0];
        if (text === "function") {
            words.splice(0, 2);
            continue;
        }
        const closer = OPENERS.get(text);
        if (closer) {
            closers.push(closer);
            inside = true;
        } else if (text === closers.at(-1)) closers.pop();
        if (!COMMAND_FOLLOWS.has(text)) break;
        words.shift();
    }
    return inside;
}

/**
 * Splits arguments into options and operands. Short options are returned as single letters and long options as written. `withValue` lists the short options
 * that take a value, and `withSuffix` those whose value can only be attached.
 */
function parseOptions(args: Word[], withValue: string, withSuffix = ""): { options: string[]; operands: Word[] } {
    const options: string[] = [];
    const operands: Word[] = [];
    for (let index = 0; index < args.length; index++) {
        const word = args[index]!;
        const { text } = word;
        if (text === "--") {
            operands.push(...args.slice(index + 1));
            break;
        }
        if (!text.startsWith("-") || text === "-") operands.push(word);
        else if (text.startsWith("--")) {
            options.push(text);
            // The value of a long option can be the next word, so the operands are not certain.
            if (/^--(?:lines|bytes|expression|file|suffix|target-directory)$/.test(text)) index++;
        } else {
            for (let at = 1; at < text.length; at++) {
                const letter = text[at]!;
                options.push(letter);
                if (withSuffix.includes(letter)) break;
                if (!withValue.includes(letter)) continue;
                if (at === text.length - 1) index++;
                break;
            }
        }
    }
    return { options, operands };
}
