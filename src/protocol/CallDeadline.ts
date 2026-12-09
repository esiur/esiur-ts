import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import { LeaseErrors, MAXIMUM_CALL_DEADLINE } from "../data/Leases.js";

// The deadlines of calls (docs/call-deadline.md): the clock and the timer both sides use, what a
// node keeps of a call it serves, and what a function is told of it.

/** Milliseconds of a clock that never goes back. */
export function monotonicNow(): number {
  return performance.now();
}

/** The error of a call whose request carried `milliseconds` as its `Deadline`. */
export function deadlineExceeded(milliseconds: number): AsyncException {
  return new AsyncException(
    ErrorType.Management,
    ExceptionCode.DeadlineExceeded,
    LeaseErrors.deadlineExceeded(milliseconds),
  );
}

/**
 * Runs `callback` once {@link monotonicNow} reaches `endsAt`, never before: a timer may fire
 * early by a fraction of a millisecond. It does not keep the process alive.
 *
 * @returns stops the timer
 */
export function startDeadlineTimer(endsAt: number, callback: () => void): () => void {
  let timer: ReturnType<typeof setTimeout>;
  const arm = (): void => {
    const left = Math.min(Math.max(Math.ceil(endsAt - monotonicNow()), 0), MAXIMUM_CALL_DEADLINE);
    timer = setTimeout(() => (monotonicNow() < endsAt ? arm() : callback()), left);
    (timer as { unref?: () => void }).unref?.();
  };
  arm();
  return () => clearTimeout(timer);
}

/**
 * What a function is told of the call that runs it. A function declared with
 * `@Export(type, args, { context: true })` gets it as the argument after the declared ones.
 */
export interface InvocationContext {
  /**
   * Aborted at the deadline of the call, and when a stream is terminated; its `reason` at the
   * deadline is the `DeadlineExceeded` error. The result of a function that runs on is dropped.
   */
  readonly signal: AbortSignal;
  /**
   * Whole milliseconds left of the deadline, 0 once it has passed, `undefined` for a call with
   * none. A function that calls another resource passes it on as `EpCallOptions.deadline`.
   */
  readonly timeLeft: number | undefined;
}

/**
 * The deadline of one call this node serves, made as the request is read off the connection,
 * which starts its clock. It does nothing until the request turns out to carry a deadline.
 */
export class ServedDeadline {
  private readonly arrivedAt = monotonicNow();
  private milliseconds: number | null = null;
  private stopTimer: (() => void) | undefined;
  private controller: AbortController | undefined;
  private hasPassed = false;
  private cleared = false;

  /** @param answer answers the call with `DeadlineExceeded`; run once, and not once {@link clear}ed */
  constructor(private readonly answer: (milliseconds: number) => void) {}

  /** The request carries this `Deadline`. */
  start(milliseconds: number): void {
    this.milliseconds = milliseconds;
    if (this.left <= 0) this.pass();
    else this.stopTimer = startDeadlineTimer(this.arrivedAt + milliseconds, () => this.pass());
  }

  /** Whether the call has a deadline. */
  get isSet(): boolean {
    return this.milliseconds !== null;
  }

  /** Whether the deadline ended the call, which is then answered. */
  get passed(): boolean {
    return this.hasPassed;
  }

  private get left(): number {
    return this.milliseconds === null ? Infinity : this.arrivedAt + this.milliseconds - monotonicNow();
  }

  /** See {@link InvocationContext.timeLeft}. */
  get timeLeft(): number | undefined {
    return this.milliseconds === null ? undefined : Math.max(Math.floor(this.left), 0);
  }

  /** What {@link signal} belongs to; a stream aborts it when it is terminated. */
  get abort(): AbortController {
    if (!this.controller) {
      this.controller = new AbortController();
      if (this.hasPassed) this.controller.abort(deadlineExceeded(this.milliseconds!));
    }
    return this.controller;
  }

  get signal(): AbortSignal {
    return this.abort.signal;
  }

  /**
   * Whether the deadline has passed, by the clock: a timer that is late, behind a function that
   * held the thread, does not let a late result through. The call is ended here if it is due.
   */
  check(): boolean {
    if (!this.hasPassed && !this.cleared && this.left <= 0) this.pass();
    return this.hasPassed;
  }

  /** The deadline: the call is answered, then everything that works for it is told. */
  pass(): void {
    if (this.hasPassed || this.cleared) return;
    this.hasPassed = true;
    this.stopTimer?.();
    this.answer(this.milliseconds!);
    this.controller?.abort(deadlineExceeded(this.milliseconds!));
  }

  /** The call ended another way. */
  clear(): void {
    this.cleared = true;
    this.stopTimer?.();
  }

  /** What a function that asks for its context is given. */
  context(): InvocationContext {
    const timeLeft = (): number | undefined => this.timeLeft;
    return {
      signal: this.signal,
      get timeLeft() {
        return timeLeft();
      },
    };
  }
}
