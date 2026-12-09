// Calls sys/model on a node, by default the one server.ts runs:
//
//     npm run example:infer:client [-- ws://127.0.0.1:51018]

import { EpConnection, Tensor, t } from "esiur";

const connection = await EpConnection.connect(process.argv[2] ?? "ws://127.0.0.1:51018");
const model = await connection.get("sys/model");

// Two sentences of up to four tokens, and one 8x8 image for each.
const inputIds = new Tensor(t.i64, [2, 4], BigInt64Array.of(101n, 7592n, 2088n, 102n, 101n, 7592n, 102n, 0n));
const attentionMask = new Tensor(t.i64, [2, 4], BigInt64Array.of(1n, 1n, 1n, 1n, 1n, 1n, 1n, 0n));
const pixelValues = new Tensor(t.f32, [2, 3, 8, 8], new Float32Array(2 * 3 * 8 * 8).fill(0.5));

// Each tensor is an argument of its own, so one too large for a packet is leased by itself.
const logits: Tensor = await model.infer(inputIds, attentionMask, pixelValues);

console.log(`shape [${logits.shape.join(", ")}]`);
console.log(`logits [${Array.from(logits.data as Float32Array).join(", ")}]`);

connection.close();
