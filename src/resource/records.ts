import { Tdu } from "../data/Tdu.js";
import { TduClass } from "../data/TduClass.js";
import { TduIdentifier } from "../data/TduIdentifier.js";
import {
  TruTypeDef,
  canUseTypeOfTarget,
  type Tru,
  registerTypeDefResolver,
} from "../data/Tru.js";
import { composeInternal, registerComposer } from "../data/Codec.js";
import { castContained, isCastDeclaration } from "../data/TensorCast.js";
import { merge } from "../data/DC.js";
import { TruIdentifier } from "../data/TruIdentifier.js";
import { Int64, UInt8, UInt32, UInt64 } from "../data/widths.js";
import { wellKnownTypeDefByType } from "../data/wellKnown.js";
import type { ITypeDef } from "../data/types/ITypeDef.js";
import type { LocalTypeDef } from "./typedef.js";
import type { Warehouse } from "./Warehouse.js";

/**
 * Marker base class for record (data-transfer) types. A record exposes
 * `@Export`ed properties and serializes as a Typed TDU referencing its
 * {@link LocalTypeDef} (port of C# `Record`/`IRecord`).
 */
export class Record {}

/** True if a value is a record instance. */
export function isRecord(value: unknown): value is Record {
  return value instanceof Record;
}

/**
 * A field of a well-known record declared as an unsigned integer, written as that type: a number
 * carries no width and would compose as a signed `Int8` (docs/tensor-quantized.md, "QuantizedTensor").
 *
 * Only an integer the declared type holds is written as it. A decoded record keeps its fields as
 * the wire gave them, and a relay forwards it unchecked, so any other value is written as it was
 * received, never narrowed: an integer out of range as the narrowest integer type that holds it
 * (`Packing` 300 as `UInt16`, `BlockSize` -1 as `Int8`), anything else (`Null`, a fraction, a
 * `Bool`, a string) by the general composer. The node that binds the record then refuses it by
 * rule 0 of "Validation" with the value that was sent.
 */
function wellKnownField(declared: Tru | undefined, value: unknown): unknown {
  if (!declared) return value;
  const maximum =
    declared.identifier === TruIdentifier.UInt8 ? 0xff : declared.identifier === TruIdentifier.UInt32 ? 0xffff_ffff : null;
  if (maximum === null) return value;
  let integer: bigint;
  if (typeof value === "number" && Number.isSafeInteger(value)) integer = BigInt(value);
  else if (typeof value === "bigint") integer = value;
  else return value;
  if (integer >= 0n && integer <= BigInt(maximum))
    return maximum === 0xff ? new UInt8(Number(integer)) : new UInt32(Number(integer));
  if (integer < 0n) return integer >= -(1n << 63n) ? new Int64(integer) : value;
  return integer < 1n << 64n ? new UInt64(integer) : value;
}

/**
 * Compose a record as a Typed TDU: `TruTypeDef` metadata + each property value. The class of a
 * well-known definition is looked up in the built-in table first, so a record such as
 * `QuantizedTensor` composes without a warehouse.
 */
export function recordCompose(value: object, warehouse: Warehouse, connection: unknown): Tdu {
  const builtIn = wellKnownTypeDefByType(value.constructor);
  const typeDef = (builtIn ?? warehouse.getLocalTypeDefByType(value.constructor)) as LocalTypeDef;
  const metadata = new TruTypeDef(false, typeDef);

  const bag = value as { [key: string]: unknown };
  const parts: Uint8Array[] = [];

  for (const pt of typeDef.template.properties) {
    // A field declared as a tensor or as a list follows the tensor casting
    // rules (docs/tensor-type.md, "Casting").
    const field = isCastDeclaration(pt.valueType)
      ? castContained(
          pt.valueType,
          bag[pt.name],
          () => `Property \`${pt.name}\` of record \`${typeDef.name}\``,
        )
      : builtIn
        ? wellKnownField(pt.valueType, bag[pt.name])
        : bag[pt.name];
    const tdu = composeInternal(field, warehouse, connection);
    // A head is written in full, even where the declared field fixes every size
    // (docs/tensor-arguments.md, "Where a head is valid").
    if (
      !tdu.head &&
      tdu.tduClass === TduClass.Typed &&
      pt.valueType &&
      tdu.metadata &&
      canUseTypeOfTarget(pt.valueType, tdu.metadata as Tru)
    ) {
      const d = tdu.composed.subarray(tdu.contentOffset);
      parts.push(new Tdu(TduIdentifier.TypeOfTarget, d, d.length).composed);
    } else {
      parts.push(tdu.composed);
    }
  }

  const payload = merge(...parts);
  return new Tdu(TduIdentifier.Typed, payload, payload.length, metadata, connection);
}

// Wire records into the serializer:
//  - compose: recognize record instances and produce their Typed TDU.
//  - decode: resolve a TypeDef id to its definition via the warehouse.
registerComposer((value, warehouse, connection) =>
  isRecord(value) ? recordCompose(value, warehouse as Warehouse, connection) : undefined,
);
registerTypeDefResolver((warehouse, id): ITypeDef =>
  (warehouse as Warehouse).getLocalTypeDefById(id),
);
