/**
 * Runtime shim for `Symbol.metadata` (TC39 decorator-metadata proposal).
 *
 * TS 5 standard decorators read/write per-class metadata through `Symbol.metadata`.
 * Some runtimes (e.g. current Node) don't define it yet, so we polyfill it with a
 * registered symbol. This module must be imported before any decorated class is
 * evaluated; the decorator implementations import it for that reason, and read through
 * {@link METADATA} so that the import is never a side effect alone.
 */
declare global {
  interface SymbolConstructor {
    readonly metadata: unique symbol;
  }
}

/**
 * Defines `Symbol.metadata` where the runtime has none, as the registered symbol
 * `Symbol.for("Symbol.metadata")`: the key esbuild's and TypeScript's decorator helpers fall
 * back to, so classes this library was built with and classes an application compiles agree.
 */
function installMetadataSymbol(): symbol {
  if (typeof (Symbol as { metadata?: symbol }).metadata !== "symbol") {
    Object.defineProperty(Symbol, "metadata", {
      value: Symbol.for("Symbol.metadata"),
      writable: false,
      enumerable: false,
      configurable: true,
    });
  }
  return Symbol.metadata;
}

/**
 * The key decorator metadata is kept under on a class. Every reader of class metadata uses this,
 * never `Symbol.metadata` itself: a bundler that drops a side-effect-only import (the package's
 * `sideEffects`, or a consumer's tree-shaking) cannot drop the shim without dropping its readers.
 * The 4.0 previews up to 4.0.0-preview.1 lost it that way, and every class read as undecorated.
 */
export const METADATA: typeof Symbol.metadata = installMetadataSymbol() as typeof Symbol.metadata;
