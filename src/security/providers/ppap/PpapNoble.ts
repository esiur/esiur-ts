import { gcm } from "@noble/ciphers/aes.js";
import { argon2id } from "@noble/hashes/argon2.js";
import { hkdf } from "@noble/hashes/hkdf.js";
import { hmac } from "@noble/hashes/hmac.js";
import { sha3_256 } from "@noble/hashes/sha3.js";
import { ml_kem768 } from "@noble/post-quantum/ml-kem.js";
import type { PpapCryptoSuite } from "./PpapCrypto.js";

/** The PPAP primitives, from the `@noble` packages. */
export const noblePpapCrypto: PpapCryptoSuite = {
  sha3_256: (data) => sha3_256(data),
  hmacSha3_256: (key, data) => hmac(sha3_256, key, data),
  hkdfSha3_256: (input, salt, info, length) => hkdf(sha3_256, input, salt, info, length),
  argon2id: (password, salt, options) =>
    argon2id(password, salt, {
      version: options.version,
      m: options.memoryKiB,
      t: options.iterations,
      p: options.parallelism,
      dkLen: options.length,
    }),
  aes256GcmEncrypt: (key, nonce, aad, plaintext) => gcm(key, nonce, aad).encrypt(plaintext),
  aes256GcmDecrypt: (key, nonce, aad, ciphertext) => gcm(key, nonce, aad).decrypt(ciphertext),
  mlKem768KeyGen: (seed) => ml_kem768.keygen(seed),
  mlKem768Encapsulate: (publicKey) => ml_kem768.encapsulate(publicKey),
  mlKem768Decapsulate: (cipherText, secretKey) => ml_kem768.decapsulate(cipherText, secretKey),
};
