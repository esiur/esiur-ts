/** What {@link KeepAlive} needs of its connection. */
export interface KeepAliveHost {
  /** Milliseconds between an answer and the next request; not positive turns keep-alive off. */
  interval(): number;
  /** Milliseconds without any sign of the peer after which it counts as gone. */
  time(): number;
  /** Bytes handed to the transport so far in this session. */
  sentBytes(): number;
  /** Bytes of those the transport has not written yet. */
  unsentBytes(): number;
  /** Sends one `KeepAlive`; settles when the peer answers it in any way. */
  request(): PromiseLike<unknown>;
  /** The peer is gone: called once, after {@link KeepAlive.stop}. */
  lost(silentFor: number): void;
}

/** A deadline that fires this much after its time was held back: a sleeping or throttled page. */
const LATE_MS = 2_000;
/** The longest delay `setTimeout` takes; a longer one would fire at once. */
const MAXIMUM_DELAY = 0x7fff_ffff;

/**
 * Finds a connection that died without closing (docs/connection-state.md, "Keep-alive"). Asks the
 * peer for an answer at an interval and reports it lost when nothing at all arrives for a time.
 *
 * Two things keep it from taking a live connection for a dead one. Everything received counts,
 * and so does the transport writing out what was queued before the request, since a long transfer
 * delays the answer. And a deadline that fires late, because the machine slept or the browser
 * throttled the page, says nothing about the peer (its answer may be waiting behind the timer),
 * so the peer is asked once more.
 */
export class KeepAlive {
  private timer?: ReturnType<typeof setTimeout>;
  private running = false;
  /** Grows with every request and stop: an answer to an earlier one changes nothing. */
  private round = 0;
  private heardAt = 0;
  private dueAt = 0;
  private secondChance = false;
  private sentBefore = 0;
  private unsentBefore = 0;

  constructor(private readonly host: KeepAliveHost) {}

  /** Begin with a new session. */
  start(): void {
    this.stop();
    if (!(this.host.interval() > 0 && this.host.time() > 0)) return;
    this.running = true;
    this.heardAt = now();
    watchForWaking(this);
    this.waitForNext();
  }

  stop(): void {
    this.running = false;
    this.round++;
    if (this.timer) clearTimeout(this.timer);
    this.timer = undefined;
    awaitingWake.delete(this);
  }

  /** Something arrived. */
  received(): void {
    if (this.running) this.heardAt = now();
  }

  /** The page or the network came back: ask now instead of at the next interval. */
  check(): void {
    if (this.running) this.ask(true);
  }

  private waitForNext(): void {
    this.setTimer(this.host.interval(), () => this.ask(false));
  }

  private ask(secondChance: boolean): void {
    const round = ++this.round;
    this.secondChance = secondChance;
    this.heardAt = now();
    this.noteProgress();
    this.waitForAnswer(this.host.time());
    const answered = (): void => {
      if (this.running && round === this.round) this.waitForNext();
    };
    // An error is an answer too. One that fails because the connection closes finds it stopped.
    this.host.request().then(answered, answered);
  }

  private waitForAnswer(delay: number): void {
    this.setTimer(delay, () => this.judge());
  }

  private judge(): void {
    const time = this.host.time();
    if (this.wroteBacklog()) this.heardAt = now();
    const silentFor = now() - this.heardAt;
    // A timer may fire a fraction of a millisecond early.
    if (silentFor < time - 1) {
      this.waitForAnswer(time - silentFor);
      return;
    }
    if (now() - this.dueAt > LATE_MS && !this.secondChance) {
      this.ask(true);
      return;
    }
    this.stop();
    this.host.lost(Math.round(silentFor));
  }

  private noteProgress(): void {
    this.sentBefore = this.host.sentBytes();
    this.unsentBefore = this.host.unsentBytes();
  }

  /**
   * Whether the transport wrote some of what was queued at the last look. Only a queue counts:
   * the operating system takes small packets for a dead peer as readily as for a live one.
   */
  private wroteBacklog(): boolean {
    const queued = this.unsentBefore;
    const written = this.sentBefore - queued;
    this.noteProgress();
    return queued > 0 && this.sentBefore - this.unsentBefore > written;
  }

  private setTimer(delay: number, then: () => void): void {
    if (this.timer) clearTimeout(this.timer);
    const bounded = Math.min(delay, MAXIMUM_DELAY);
    this.dueAt = now() + bounded;
    this.timer = setTimeout(then, bounded);
    (this.timer as { unref?: () => void }).unref?.();
  }
}

/** The clock timers run on, where there is one: it does not jump when the date is set. */
function now(): number {
  return globalThis.performance?.now() ?? Date.now();
}

// ---- a browser page that comes back ------------------------------------------------------------

/** Those to ask again when the page is shown or the network returns. */
const awaitingWake = new Set<KeepAlive>();
let listening = false;

function wake(): void {
  for (const keepAlive of [...awaitingWake]) keepAlive.check();
}

/** Adds the page's listeners once, for every connection; does nothing outside a browser. */
function watchForWaking(keepAlive: KeepAlive): void {
  const scope = globalThis as unknown as {
    document?: { visibilityState?: string; addEventListener?: (type: string, listener: () => void) => void };
    addEventListener?: (type: string, listener: () => void) => void;
  };
  if (typeof scope.document?.addEventListener !== "function" || typeof scope.addEventListener !== "function") return;
  awaitingWake.add(keepAlive);
  if (listening) return;
  listening = true;
  const page = scope.document;
  page.addEventListener!("visibilitychange", () => {
    if (page.visibilityState === "visible") wake();
  });
  scope.addEventListener("online", wake);
}
