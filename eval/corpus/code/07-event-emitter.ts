// A typed event emitter: listeners are checked against a map from event name to payload.

type Listener<Payload> = (payload: Payload) => void;

export interface Subscription {
  /** Removes the listener. Calling it twice is harmless. */
  unsubscribe(): void;
}

export class Emitter<Events extends Record<string, unknown>> {
  private readonly listeners: { [K in keyof Events]?: Set<Listener<Events[K]>> } = {};

  on<K extends keyof Events>(event: K, listener: Listener<Events[K]>): Subscription {
    let set = this.listeners[event];
    if (set === undefined) {
      set = new Set();
      this.listeners[event] = set;
    }
    set.add(listener);
    return {
      unsubscribe: () => {
        set.delete(listener);
      },
    };
  }

  /** Registers a listener that is removed after its first call. */
  once<K extends keyof Events>(event: K, listener: Listener<Events[K]>): Subscription {
    const subscription = this.on(event, (payload) => {
      subscription.unsubscribe();
      listener(payload);
    });
    return subscription;
  }

  /**
   * Calls every listener of an event. A listener that throws does not stop the others; the
   * errors are collected and returned.
   */
  emit<K extends keyof Events>(event: K, payload: Events[K]): unknown[] {
    const errors: unknown[] = [];
    const set = this.listeners[event];
    if (set === undefined) {
      return errors;
    }
    // Copy first: a listener may subscribe or unsubscribe while we iterate.
    for (const listener of [...set]) {
      try {
        listener(payload);
      } catch (error) {
        errors.push(error);
      }
    }
    return errors;
  }

  listenerCount<K extends keyof Events>(event: K): number {
    return this.listeners[event]?.size ?? 0;
  }

  /** Resolves with the next payload of an event, or rejects after `timeoutMs`. */
  next<K extends keyof Events>(event: K, timeoutMs: number): Promise<Events[K]> {
    return new Promise((resolve, reject) => {
      const subscription = this.once(event, (payload) => {
        clearTimeout(timer);
        resolve(payload);
      });
      const timer = setTimeout(() => {
        subscription.unsubscribe();
        reject(new Error(`no "${String(event)}" event within ${timeoutMs} ms`));
      }, timeoutMs);
    });
  }
}

// Example

interface DownloadEvents extends Record<string, unknown> {
  progress: { received: number; total: number };
  done: { path: string; bytes: number };
  failed: { reason: string };
}

const download = new Emitter<DownloadEvents>();

const bar = download.on("progress", ({ received, total }) => {
  const percent = total === 0 ? 0 : Math.round((received / total) * 100);
  console.log(`${percent.toString().padStart(3)} %`);
});

download.once("done", ({ path, bytes }) => {
  bar.unsubscribe();
  console.log(`saved ${bytes} bytes to ${path}`);
});

download.emit("progress", { received: 512, total: 2048 });
download.emit("progress", { received: 2048, total: 2048 });
download.emit("done", { path: "/tmp/report.pdf", bytes: 2048 });
console.log(download.listenerCount("progress")); // 0
