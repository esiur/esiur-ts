import { Tdu } from "../data/Tdu.js";
import { TduClass } from "../data/TduClass.js";
import { TduIdentifier } from "../data/TduIdentifier.js";
import {
  TruComposite,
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
import { receivedRecordType } from "../data/receivedRecords.js";
import { wellKnownTypeDefByType, wireFieldNote } from "../data/wellKnown.js";
import { TypedList } from "../data/descriptors.js";
import type { ITypeDef } from "../data/types/ITypeDef.js";
import { encodeDeclared } from "./declaredEncoding.js";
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
 * A field of a well-known record declared as an unsigned integer, or as a list of them, written
 * as that type: a number carries no width and would compose as a signed `Int8`, and a plain array
 * as a `List` (docs/tensor-quantized.md, "QuantizedTensor").
 *
 * Only an integer the declared type holds is written as it. A decoded record keeps its fields as
 * the wire gave them, and a relay forwards it unchecked, so any other value is written as it was
 * received, never narrowed: an integer out of range as the narrowest integer type that holds it
 * (`Packing` 300 as `UInt16`, `Width` -1 as `Int8`), anything else (`Null`, a fraction, a
 * `Bool`, a string, a list that holds one of them) by the general composer. The node that binds
 * the record then refuses it by rule 0 of "Validation".
 */
function wellKnownField(declared: Tru | undefined, value: unknown): unknown {
  if (!declared) return value;
  if (declared instanceof TruComposite && declared.identifier === TruIdentifier.TypedList) {
    const element = declared.subTypes[0];
    if (element.identifier !== TruIdentifier.UInt32 || !isIntegerList(value)) return value;
    const items: number[] = [];
    for (const item of Array.from(value as ArrayLike<unknown>)) {
      const integer =
        typeof item === "number" && Number.isSafeInteger(item) ? item : typeof item === "bigint" ? Number(item) : -1;
      if (!(integer >= 0 && integer <= 0xffff_ffff)) return value;
      items.push(integer);
    }
    return new TypedList(element, items);
  }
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

/** A plain array, or a typed array of an integer type: what a list of integers is held in. */
function isIntegerList(value: unknown): boolean {
  return (
    Array.isArray(value) ||
    (ArrayBuffer.isView(value) &&
      !(value instanceof DataView) &&
      !(value instanceof Float32Array) &&
      !(value instanceof Float64Array))
  );
}

/**
 * Compose a record as a Typed TDU: `TruTypeDef` metadata + each property value. The class of a
 * well-known definition is looked up in the built-in table first, so a record such as
 * `QuantizedTensor` composes without a warehouse.
 */
export function recordCompose(value: object, warehouse: Warehouse, connection: unknown): Tdu {
  const builtIn = wellKnownTypeDefByType(value.constructor);
  const typeDef = (builtIn ?? warehouse.getLocalTypeDefByType(value.constructor)) as LocalTypeDef;
  const bag = value as { [key: string]: unknown };

  return composeRecord(typeDef, typeDef.template.properties, warehouse, connection, (pt) => {
    // A field declared as a tensor or as a list follows the tensor casting
    // rules (docs/tensor-type.md, "Casting").
    // A field of a well-known record that did not arrive as its declared integer type is written
    // as it arrived, so a relay passes on what the node that binds the record has to judge
    // (docs/tensor-quantized.md, rule 0 of "Validation").
    const arrived = builtIn ? wireFieldNote(value, pt.name)?.bytes : null;
    if (arrived) return { bytes: arrived };
    return {
      value: builtIn
        ? wellKnownField(pt.valueType, bag[pt.name])
        : isCastDeclaration(pt.valueType)
          ? castContained(
              pt.valueType,
              bag[pt.name],
              () => `Property \`${pt.name}\` of record \`${typeDef.name}\``,
            )
          : bag[pt.name],
    };
  });
}

/**
 * A record given as a plain object, encoded by the record type a member declares
 * (docs/declared-types.md): the definition, local or the peer's, and the value of each of its
 * fields in the definition's order. Made by `encodeDeclared`; composes as that record.
 */
export class DeclaredRecord {
  constructor(
    readonly typeDef: ITypeDef,
    readonly fields: readonly unknown[],
  ) {}
}

/**
 * A record of another node, to be written as the type it arrived as: a relay passes it on. Its
 * lists and maps are typed as the definition declares them; a field that does not fit is written
 * as it is, for the node that binds the record to judge.
 */
function receivedRecord(typeDef: ITypeDef, value: object): DeclaredRecord {
  const bag = value as { [key: string]: unknown };
  return new DeclaredRecord(
    typeDef,
    typeDef.properties.map((property) => {
      const field = bag[property.name];
      if (receivedRecordType(field)) return field;
      try {
        return encodeDeclared(property.valueType, field, () => `Field \`${property.name}\` of \`${typeDef.name}\``);
      } catch {
        return field;
      }
    }),
  );
}

/** Compose a {@link DeclaredRecord} as a Typed TDU of its definition. */
function declaredRecordCompose(value: DeclaredRecord, warehouse: unknown, connection: unknown): Tdu {
  const properties = value.typeDef.properties;
  return composeRecord(value.typeDef, properties, warehouse, connection, (pt) => {
    const field = value.fields[properties.indexOf(pt)];
    return {
      value: isCastDeclaration(pt.valueType)
        ? castContained(pt.valueType, field, () => `Property \`${pt.name}\` of record \`${value.typeDef.name}\``)
        : field,
    };
  });
}

/**
 * The Typed TDU of a record of `typeDef`: `TruTypeDef` metadata, then each field. A field whose
 * type is the one declared is written as `TypeOfTarget`; `field` gives either the value of a
 * field or the bytes it is written as.
 */
function composeRecord<P extends { name: string; valueType?: Tru }>(
  typeDef: ITypeDef,
  properties: ReadonlyArray<P>,
  warehouse: unknown,
  connection: unknown,
  field: (property: P) => { bytes?: Uint8Array; value?: unknown },
): Tdu {
  const metadata = new TruTypeDef(false, typeDef);
  const parts: Uint8Array[] = [];

  for (const pt of properties) {
    const given = field(pt);
    if (given.bytes) {
      parts.push(given.bytes);
      continue;
    }
    const tdu = composeInternal(given.value, warehouse, connection);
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
registerComposer((value, warehouse, connection) => {
  if (value instanceof DeclaredRecord) return declaredRecordCompose(value, warehouse, connection);
  const received = receivedRecordType(value);
  if (received) return declaredRecordCompose(receivedRecord(received, value as object), warehouse, connection);
  return isRecord(value) ? recordCompose(value, warehouse as Warehouse, connection) : undefined;
});
//    A peer refers to a type this node relays by the id this node gave it.
registerTypeDefResolver((warehouse, id): ITypeDef => {
  const own = warehouse as Warehouse;
  return own.relayedTypeDefById?.(id) ?? own.getLocalTypeDefById(id);
});
