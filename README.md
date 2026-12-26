# Pi Decision Compaction

Replaces Pi's written compaction summary with a trimmed, word-for-word copy of the session. An OpenRouter decision model scores which parts of tool inputs, tool outputs and messages the remaining work still needs. Your own messages are never cut. The `recall` tool returns what was cut.

Based on [Drexpactor](https://github.com/nace-ai/drexpactor) 0.3.1, commit `1afb58aed327d74014e3d7377119b81a6dd3b32a`, MIT.

## Requirements

- Pi (verified with 1.12.0).
- An OpenRouter credential and an OpenRouter classifier model with a context window of at least 262,144 tokens.

## Install

```sh
pi install git:github.com/Wattam/pi-decision-compaction
```

1. Set the decision model in `~/.pi/agent/settings.json`. See [Settings](#settings).
2. Run `/login openrouter`.
3. Run `/reload`.

## Settings

```json
"decisionCompaction": {
    "decisionModel": "<OpenRouter classifier model ID>",
    "triggerTokens": 200000,
    "keepShare": 0.35
}
```

| Field           | Default                    | Meaning |
|-----------------|----------------------------|---------|
| `decisionModel` | Top-level `decisionModel`  | Model that scores the session. |
| `triggerTokens` | `200000`                   | Context size that starts automatic compaction. A positive integer. |
| `keepShare`     | `0.35`                     | Largest share of the room beside the system prompt and the tools that the conversation may keep. Less is kept when the rest is of little use. Greater than 0 and less than 1. |

An invalid value shows a warning at startup and its default is used. Changes take effect after `/reload`.

The context after a compaction is at most about `overhead + keepShare * (trigger - overhead)` tokens. The overhead is the system prompt and the tools. It and the characters per token are estimated from the usage that the session's responses report. Without usage data, 2 characters count as one token.

## Trigger

- If the chat model's context window is larger than `triggerTokens`, the trigger is `triggerTokens`. Otherwise it is the window minus Pi's `reserveTokens`, including `compaction.modelOverrides`.
- The context size is checked after every completed turn. Pi's own threshold check is cancelled below the trigger. Pi then shows `Auto-compaction cancelled`.
- `compaction.enabled: false` turns off automatic compaction. `/compact` still works.

## File lists

The summary ends with the files that were read and modified. They come from the `read`, `write` and `edit` tools and from simple `bash` commands, such as `cat`, `sed -i`, `rm` and output redirections. Paths with variables or globs, temporary files, and commands that may not have run are left out.

## Fallback

Pi's own compaction runs at the same trigger in these cases:

| Case | Message |
|------|---------|
| No usable decision model | One warning at startup |
| A decision-model request fails or takes more than 70 seconds, or more than 10% of the answers are missing or invalid | One warning |
| The archive cannot be written | One warning |
| Nothing would be cut, or the result is over the limit | None |
| The session is not saved (`--no-session`) | None |

A request is retried once after a rate limit, a server error or a network error, within the same 70 seconds. Parts without a valid answer are treated as needed.

## Records and cost

Each compaction entry of this extension saves in `details.decisionCompaction` the decision model, the number of requests, the duration, the usage and the scores by question ID. For a fallback it saves the reason.

Pi's cost displays count the requests of the decision model, including those before a fallback and those of `recall`. If Pi creates the entry itself (`/compact` or overflow recovery), only the usage and the reason are saved.

## `recall`

`recall` takes `{ "questions": string[] }` with 1 to 10 questions. It returns up to 3 original passages per question with their archive lines. It searches the active branch. It leaves out text that is already in the context, and the inputs and outputs of earlier `recall` calls. Of passages with the same text it returns only the newest. It is registered only with a usable decision model.

## Archive

- Path: `<agent dir>/decision-compaction/<session ID>.txt`.
- Content: the original text of all branches of the session, without images, thinking, and `!!` commands.
- Modes on POSIX systems: `0700` for the directory and `0600` for the file.
- Archives are never deleted automatically. Delete the files yourself.

## Privacy and limits

- A session that does not fit in one request is scored in parts. Each request also has the beginnings of the user's messages and of the later session, as far as they fit. A higher `triggerTokens` means more parts and less accurate cuts.
- Every compaction scores the whole session again from the original text. Later compactions of a long session send more requests.
- Each scoring request is sent twice, the second time with the questions in reversed order, and the mean counts. If this would take more than 20 requests, each is sent once.
- Exact copies of newer text, and older `read` outputs of a file that was read again completely, are cut without a question. They are still sent as part of the session.
- Scoring and `recall` send most of the session, including tool outputs, to OpenRouter and the model's provider. Secrets are not redacted.
- Free OpenRouter models allow 20 requests per minute, and 50 or 1,000 requests per day depending on the credits purchased. A request that still hits a limit after its retry is a failed request.

## Compaction message

Pi's compaction messages show the context size before and after, for example `Compacted from 250k to 70k tokens`. The size after is an estimate. This patches the private `InteractiveMode.addMessageToChat`.

## Status event

Other extensions can ask for the active trigger and kept size. Send `{ ctx, reply }` on `pi.events` as `pi-decision-compaction:status`. The extension calls `reply` once, synchronously. The types are in `status.ts`. `limit` is the maximum kept size of the conversation in tokens, without the system prompt and the tools.

Custom messages with the type `harness` are treated as status lines. They are left out of the kept copy and of `recall`.

## Development

Use Node.js 26 and Pi 1.12.0. Run from this package directory:

```sh
npm ci
npm run link:host
npm run typecheck
npm test
```

For a checkout outside the managed Pi `extensions/` directory, set `PI_HOST_NODE_MODULES` to the Pi release's `node_modules` directory before linking. Run `npm run link:host` again after `npm ci`. Pi supplies the peer packages at runtime.

Tests use fake models. They require no provider credentials.

## License

[MIT](LICENSE).
