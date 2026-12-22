/**
 * `esiur/ppap`: PPAP with ML-KEM-768 (`ppap-mlkem768-v1`). Its own entry point, as `esiur/react`
 * is, because it needs packages the core does not: `@noble/post-quantum`, `@noble/hashes` and
 * `@noble/ciphers`. A host that does not import it never loads them.
 */
import { setPpapCrypto } from "./PpapCrypto.js";
import { noblePpapCrypto } from "./PpapNoble.js";

setPpapCrypto(noblePpapCrypto);

export {
  PpapProtocol,
  PpapIdentityRole,
  setPpapCrypto,
  type PpapCryptoSuite,
  type PpapArgon2Options,
} from "./PpapCrypto.js";
export { noblePpapCrypto } from "./PpapNoble.js";
export * from "./PpapModels.js";
export { PpapMessageType } from "./PpapWire.js";
export * from "./PpapAuthenticationHandler.js";
export * from "./PpapAuthenticationProvider.js";
