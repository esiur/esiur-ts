import { StreamMode } from "../data/types/StreamMode.js";
import type { AsyncStreamReply } from "../core/AsyncStreamReply.js";
import type { FunctionTemplate } from "../resource/template.js";
import type { ServedDeadline } from "./CallDeadline.js";

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

/** Result of {@link ServerInvocationContext.pullAsync}. */
export interface PullResult {
  done: boolean;
  value?: unknown;
}

/**
 * Server-side tracking for one in-flight streamed function call (port of C#
 * `InvocationContext`, scoped to what `PullStream`/`TerminateExecution`/
 * `HaltExecution`/`ResumeExecution` need). Wraps whatever iterator a
 * streaming function returned — `AsyncIterable`/`Iterable` is JS's native
 * equivalent of dotnet's `IAsyncEnumerable<T>`/`IEnumerable<T>` split, so
 * unlike dotnet there's no separate Push/Pull source-shape branch needed
 * here: both are driven the same way, just on a different schedule
 * (immediately, pumped, vs. only on an explicit `PullStream`).
 */
export class ServerInvocationContext {
  private readonly iterator: AsyncIterator<unknown> | Iterator<unknown>;
  private readonly abort: AbortController;
  private ended = false;
  private terminated = false;
  private halted = false;
  private resumeDeferred: Deferred<void> | undefined;
  private readonly endCallbacks: Array<() => void> = [];
  private finished = false;

  constructor(
    source: AsyncIterable<unknown> | Iterable<unknown>,
    readonly streamMode: StreamMode,
    readonly pausable: boolean,
    /** The function whose result this is; its declared return type is the type of each item. */
    readonly definition?: FunctionTemplate,
    /** The deadline of the call, which holds the signal its function may have been given. */
    private readonly deadline?: ServedDeadline | null,
  ) {
    this.abort = deadline?.abort ?? new AbortController();
    this.iterator =
      Symbol.asyncIterator in source
        ? (source as AsyncIterable<unknown>)[Symbol.asyncIterator]()
        : (source as Iterable<unknown>)[Symbol.iterator]();
  }

  /** Aborted when {@link terminate} runs — a source can observe this to stop early work of its own. */
  get signal(): AbortSignal {
    return this.abort.signal;
  }

  get isEnded(): boolean {
    return this.ended;
  }

  /** Whether something other than its source ended the stream, and has answered its call. */
  get isTerminated(): boolean {
    // A push stream that never waits leaves the timer of the deadline no turn.
    this.deadline?.check();
    return this.terminated;
  }

  /**
   * Runs `callback` once the stream has ended: its source is exhausted, it threw, or it was
   * terminated. What a call holds until its end (its argument leases) is released there.
   */
  whenEnded(callback: () => void): void {
    if (this.finished) callback();
    else this.endCallbacks.push(callback);
  }

  private finish(): void {
    if (this.finished) return;
    this.finished = true;
    for (const callback of this.endCallbacks.splice(0)) callback();
  }

  /** Advance the iterator by one item, waiting out any active halt first. */
  async pullAsync(): Promise<PullResult> {
    if (this.isTerminated || this.ended) return { done: true };
    await this.waitWhileHalted();
    if (this.ended) return { done: true };

    let r: IteratorResult<unknown>;
    try {
      r = await this.iterator.next();
    } catch (error) {
      // What a source throws because it was stopped answers nothing.
      if (this.isTerminated) return { done: true };
      this.ended = true;
      this.finish();
      throw error;
    }
    // The item or the end a stopped source still gave.
    if (this.isTerminated) return { done: true };
    if (r.done) {
      this.ended = true;
      this.finish();
    }
    return { done: !!r.done, value: r.value };
  }

  /** Stop the stream: aborts {@link signal}, releases any halt wait, and closes the iterator. */
  async terminate(): Promise<void> {
    if (this.ended) {
      this.finish();
      return;
    }
    this.ended = true;
    this.terminated = true;
    this.finish();
    this.abort.abort();
    this.resumeDeferred?.resolve();
    this.resumeDeferred = undefined;
    await this.iterator.return?.();
  }

  halt(): void {
    if (this.ended) throw new Error("Cannot halt an execution that has already ended.");
    if (!this.pausable) throw new Error("This stream is not pausable.");
    if (this.halted) throw new Error("This stream is already halted.");
    this.halted = true;
    this.resumeDeferred = createDeferred<void>();
  }

  resume(): void {
    if (this.ended) throw new Error("Cannot resume an execution that has already ended.");
    if (!this.pausable) throw new Error("This stream is not pausable.");
    if (!this.halted) throw new Error("This stream is not halted.");
    this.halted = false;
    this.resumeDeferred?.resolve();
    this.resumeDeferred = undefined;
  }

  private async waitWhileHalted(): Promise<void> {
    while (this.halted && !this.ended) await this.resumeDeferred?.promise;
  }
}

/**
 * The execution of a stream that a relay passes on (docs/call-deadline.md, "Streams through a
 * relay"). It has no source: what the caller asks of it is asked of the next node.
 */
export class RelayedInvocationContext {
  private terminated = false;
  private finished = false;

  constructor(
    readonly upstream: AsyncStreamReply,
    readonly streamMode: StreamMode,
    private readonly deadline: ServedDeadline | null,
    /** Runs once the stream has ended, however. */
    private readonly ended: () => void,
  ) {}

  /** Whether something other than the next node ended the stream, and has answered its call. */
  get isTerminated(): boolean {
    this.deadline?.check();
    return this.terminated;
  }

  /** The stream ended at the next node. */
  finish(): void {
    if (this.finished) return;
    this.finished = true;
    this.ended();
  }

  /** Stop the stream at the next node, whose answer is not waited for. */
  async terminate(): Promise<void> {
    if (this.finished) return;
    this.terminated = true;
    this.finish();
    this.upstream.terminate();
  }
}

/** Duck-type check for a value with `Symbol.asyncIterator` or `Symbol.iterator`. */
export function isIterableResult(value: unknown): value is AsyncIterable<unknown> | Iterable<unknown> {
  if (value == null || typeof value !== "object") return false;
  return Symbol.asyncIterator in value || Symbol.iterator in value;
}
