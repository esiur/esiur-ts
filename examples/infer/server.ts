// Hosts sys/model on ws://127.0.0.1:51018:
//
//     npm run example:infer:server
//
// The other Esiur libraries have the same example, and any of their clients can call this node.

import { EpServer, Export, MemoryStore, Resource, Tensor, Warehouse, t } from "esiur";

const CLASSES = 2;

// null is a free dimension: a call with another element type or shape is refused before the
// function runs.
const tokens = t.tensor(t.i64, [null, null]);
const images = t.tensor(t.f32, [null, 3, null, null]);

class Model extends Resource {
  @Export(t.tensor(t.f32, [null, CLASSES]), [tokens, tokens, images])
  infer(inputIds: Tensor, attentionMask: Tensor, pixelValues: Tensor): Tensor {
    const [batch, sequence] = inputIds.shape;

    // The declarations say nothing about how the arguments relate to each other.
    if (String(attentionMask.shape) !== String(inputIds.shape) || pixelValues.shape[0] !== batch)
      throw new Error("The arguments differ in batch or sequence size.");

    // A real model runs here. This one scores a row by the mean of its unmasked ids and the
    // mean of its pixels.
    const ids = inputIds.data as BigInt64Array;
    const mask = attentionMask.data as BigInt64Array;
    const pixels = pixelValues.data as Float32Array;
    const logits = new Float32Array(batch * CLASSES);

    for (let row = 0; row < batch; row++) {
      const kept = ids
        .slice(row * sequence, (row + 1) * sequence)
        .filter((_, i) => mask[row * sequence + i] !== 0n);
      const size = pixels.length / batch;
      logits[row * CLASSES] = mean(Array.from(kept, Number));
      logits[row * CLASSES + 1] = mean(pixels.subarray(row * size, (row + 1) * size));
    }
    return new Tensor(t.f32, [batch, CLASSES], logits);
  }
}

function mean(values: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return values.length > 0 ? sum / values.length : 0;
}

const warehouse = new Warehouse();
await warehouse.put("sys", new MemoryStore());
await warehouse.put("sys/model", new Model());
await warehouse.open();

await EpServer.listen({ warehouse, host: "127.0.0.1", allowUnauthorized: true }); // loopback demo: no sign-in
console.log("serving sys/model on ws://127.0.0.1:51018; press Ctrl+C to stop");
