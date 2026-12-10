import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import { LeaseErrors, MAXIMUM_CALL_DEADLINE } from "../data/Leases.js";

// The deadlines of calls (docs/call-deadline.md): the clock and the timer both sides use, what a
// node keeps of a call it serves, which a deadline or a cancel ends, and what a function is told
// of it.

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

/** The error of a call its caller cancelled (docs/call-deadline.md, "Cancel"). */
export function callCancelled(): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.Cancelled, LeaseErrors.cancelled);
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
   * Aborted at the deadline of the call, when its caller cancels it, and when a stream is
   * terminated; its `reason` at the deadline is the `DeadlineExceeded` error, at a cancel the
   * `Cancelled` error. The result of a function that runs on is dropped.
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
 * which starts its clock. Its timer does nothing until the request turns out to carry a deadline.
 * It is also what ends the call when its caller cancels it ({@link cancel}): a deadline and a
 * cancel end a call the same way, once, with their own error.
 */
export class ServedDeadline {
  private readonly arrivedAt = monotonicNow();
  private milliseconds: number | null = null;
  private stopTimer: (() => void) | undefined;
  private controller: AbortController | undefined;
  private hasPassed = false;
  private cleared = false;
  /** The error that ended the call. */
  private ending: AsyncException | undefined;

  /**
   * @param answer answers the call with `ending`: `DeadlineExceeded`, with the `Deadline` the
   *   request carried, or `Cancelled`, with `null`; run once, and not once {@link clear}ed
   * @param done runs once the call is answered or {@link clear}ed: it is no longer in progress
   */
  constructor(
    private readonly answer: (milliseconds: number | null, ending: AsyncException) => void,
    private readonly done?: () => void,
  ) {}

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

  /** Whether the deadline or a cancel ended the call, which is then answered. */
  get passed(): boolean {
    return this.hasPassed;
  }

  /** Whether a cancel, not the deadline, ended the call. */
  get cancelled(): boolean {
    return this.ending?.code === ExceptionCode.Cancelled;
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
      if (this.hasPassed) this.controller.abort(this.ending);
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
    this.end(this.milliseconds!, deadlineExceeded(this.milliseconds!));
  }

  /**
   * Its caller cancels the call (docs/call-deadline.md, "Cancel"): it ends as at its deadline,
   * with `Cancelled`. False when the call has already ended or been answered, its deadline
   * included when it has passed by the clock and its timer is late: that ends it here.
   */
  cancel(): boolean {
    if (this.check() || this.cleared) return false;
    this.end(null, callCancelled());
    return true;
  }

  /** Ends the call once: it is answered, then everything that works for it is told. */
  private end(milliseconds: number | null, ending: AsyncException): void {
    if (this.hasPassed || this.cleared) return;
    this.hasPassed = true;
    this.ending = ending;
    this.stopTimer?.();
    this.answer(milliseconds, ending);
    this.done?.();
    this.controller?.abort(ending);
  }

  /** The call ended another way. */
  clear(): void {
    const first = !this.cleared && !this.hasPassed;
    this.cleared = true;
    this.stopTimer?.();
    if (first) this.done?.();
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
