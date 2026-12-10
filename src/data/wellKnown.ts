import { TruIdentifier } from "./TruIdentifier.js";
import { TruComposite, TruPrimitive, TruTypeDef, type Tru } from "./Tru.js";
import { TypeDefKind, type ITypeDef } from "./types/ITypeDef.js";
import { LocalTypeDef } from "../resource/typedef.js";
import { PropertyTemplate, TypeDef } from "../resource/template.js";

// Well-known definitions (docs/tensor-quantized.md, "Well-known definitions"): TypeDefs every
// library carries built in, with an id in the reserved range 0xFFFFFFFFFFFFFF00 to
// 0xFFFFFFFFFFFFFFFF, and a name, a kind and members fixed by the protocol documents, not
// derived from a class. The table is module-level, one per process and independent of any
// Warehouse, because a connection may have none.
//
// A well-known definition is frozen at 4.0: peers know it from their library, not from each
// other, so its fields are never changed. A later form is a new definition with a new id.
//
// Nothing here is built at load: the classes of Tru.ts and of the resource layer are reached
// only when a definition is first asked for, so the import cycle with Tru.ts is harmless.

/** The first TypeDef id of the range reserved for well-known definitions. */
export const WELL_KNOWN_TYPEDEF_FIRST = 0xffff_ffff_ffff_ff00n;
/** The last TypeDef id of the reserved range. */
export const WELL_KNOWN_TYPEDEF_LAST = 0xffff_ffff_ffff_ffffn;
/** `Esiur.QuantizedTensor`. */
export const QUANTIZED_TENSOR_TYPEDEF_ID = 0xffff_ffff_ffff_ff01n;
/** The name of the well-known record `QuantizedTensor`. */
export const QUANTIZED_TENSOR_NAME = "Esiur.QuantizedTensor";

/**
 * The fixed `TypeDefInfo` of `Esiur.QuantizedTensor` in its canonical form (docs/typedef-sync.md):
 * `Id` 0 and no `Signature`. The signature is computed from these bytes.
 */
const QUANTIZED_TENSOR_CANONICAL = [
  "91012190011e510301c91008000801080208040806080708080809d1010609010800491545736975722e5175616e7469",
  "7a656454656e736f7208014ae48827510301c90c080008010802080308040805c91408004906426c6f636b7309008a02",
  "c80809000900c824c90c080008010802080308040805c914080149075061636b696e6709008a010309000900c822c90c",
  "080008010802080308040805c912080249055363616c6509008a010109000900c823c90c080008010802080308040805",
  "c9130803490656616c75657309008a010109000900c822c90c080008010802080308040805c912080449055769647468",
  "09008a010809000900c826c90c080008010802080308040805c916080549095a65726f506f696e7409008a0101090009",
  "00424242",
].join("");
/** The fixed `TypeDefInfo` of `Esiur.QuantizedTensor` as `TypeDefById` answers it: its id and signature. */
const QUANTIZED_TENSOR_ANSWER = [
  "910133900130510301c91208000801080208040806080708080809080ad1011609012001ffffffffffffff4915457369",
  "75722e5175616e74697a656454656e736f7208014ae48827510301c90c080008010802080308040805c9140800490642",
  "6c6f636b7309008a02c80809000900c824c90c080008010802080308040805c914080149075061636b696e6709008a01",
  "0309000900c822c90c080008010802080308040805c912080249055363616c6509008a010109000900c823c90c080008",
  "010802080308040805c9130803490656616c75657309008a010109000900c822c90c080008010802080308040805c912",
  "08044905576964746809008a010809000900c826c90c080008010802080308040805c916080549095a65726f506f696e",
  "7409008a01010900090042424220f27300acdee1c656",
].join("");
/** The signature of `Esiur.QuantizedTensor`: the hash of {@link QUANTIZED_TENSOR_CANONICAL}. */
const QUANTIZED_TENSOR_SIGNATURE = 0x56c6e1deac0073f2n;

/** The fixed `TypeDefInfo` of a well-known definition. */
export interface WellKnownTypeDefInfo {
  /** The canonical form: `Id` 0 and no `Signature`. */
  readonly canonical: Uint8Array;
  /** The `TypeDefById` answer: the id and the signature in place. */
  readonly answer: Uint8Array;
  /** The signature, computed from the canonical form. */
  readonly signature: bigint;
}

/** True for a TypeDef id in the range reserved for well-known definitions. */
export function isWellKnownTypeDefId(id: bigint): boolean {
  return id >= WELL_KNOWN_TYPEDEF_FIRST && id <= WELL_KNOWN_TYPEDEF_LAST;
}

/**
 * A well-known definition: a {@link LocalTypeDef} with a fixed id that no Warehouse registers.
 * Its class is bound by the module that declares it ({@link registerWellKnownClass}).
 */
export class WellKnownTypeDef extends LocalTypeDef {
  /** @internal */
  constructor(
    id: bigint,
    name: string,
    template: TypeDef,
    /** The fixed `TypeDefInfo`, the only form this definition is answered in. */
    readonly info: WellKnownTypeDefInfo,
  ) {
    super(id, TypeDefKind.Record, name, template);
    this.signature = info.signature;
  }

  override createInstance(): object {
    const ctor = classes.get(this.id);
    if (!ctor) throw new Error(`${this.name} has no class: import it from the resource layer.`);
    return new ctor();
  }
}

const classes = new Map<bigint, new () => object>();
let table: Map<bigint, WellKnownTypeDef> | null = null;

function hexBytes(text: string): Uint8Array {
  const out = new Uint8Array(text.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(text.slice(i * 2, i * 2 + 2), 16);
  return out;
}

/** The members of `Esiur.QuantizedTensor`, in the order of the table in docs/tensor-quantized.md. */
function quantizedTensorTemplate(): TypeDef {
  const fields: Array<[string, Tru]> = [
    ["Blocks", new TruComposite(TruIdentifier.TypedList, true, [new TruPrimitive(TruIdentifier.UInt32)])],
    ["Packing", new TruPrimitive(TruIdentifier.UInt8)],
    ["Scale", new TruPrimitive(TruIdentifier.Dynamic)],
    ["Values", new TruPrimitive(TruIdentifier.Dynamic)],
    ["Width", new TruPrimitive(TruIdentifier.UInt32)],
    ["ZeroPoint", new TruPrimitive(TruIdentifier.Dynamic)],
  ];
  const template = new TypeDef(
    QUANTIZED_TENSOR_NAME,
    fields.map(([name, type], index) => new PropertyTemplate(name, index, type)),
  );
  template.version = 1;
  return template;
}

function builtIns(): Map<bigint, WellKnownTypeDef> {
  if (table) return table;
  table = new Map();
  table.set(
    QUANTIZED_TENSOR_TYPEDEF_ID,
    new WellKnownTypeDef(QUANTIZED_TENSOR_TYPEDEF_ID, QUANTIZED_TENSOR_NAME, quantizedTensorTemplate(), {
      canonical: hexBytes(QUANTIZED_TENSOR_CANONICAL),
      answer: hexBytes(QUANTIZED_TENSOR_ANSWER),
      signature: QUANTIZED_TENSOR_SIGNATURE,
    }),
  );
  return table;
}

/** The well-known definition with this id, or `undefined` when it is not one this library has. */
export function wellKnownTypeDefById(id: bigint): WellKnownTypeDef | undefined {
  return isWellKnownTypeDefId(id) ? builtIns().get(id) : undefined;
}

/** The well-known definition of a class, or `undefined` when the class is not one. */
export function wellKnownTypeDefByType(ctor: Function): WellKnownTypeDef | undefined {
  for (const [id, bound] of classes) if (bound === ctor) return builtIns().get(id);
  return undefined;
}

/** The well-known definition of this name, or `undefined`. */
export function wellKnownTypeDefByName(name: string): WellKnownTypeDef | undefined {
  for (const definition of builtIns().values()) if (definition.name === name) return definition;
  return undefined;
}

/** True when `typeDef` is one of the built-in well-known definitions. */
export function isWellKnownTypeDef(typeDef: ITypeDef): typeDef is WellKnownTypeDef {
  return typeDef instanceof WellKnownTypeDef;
}

/**
 * Resolves a `LocalType64` id in the reserved range to its built-in definition.
 *
 * @throws Error `TypeDef 18446744073709551362 is reserved and not known here.` for an id in the
 *   range that this library has no definition for
 */
export function resolveWellKnownTypeDef(id: bigint): WellKnownTypeDef {
  const definition = wellKnownTypeDefById(id);
  if (!definition) throw new Error(`TypeDef ${id} is reserved and not known here.`);
  return definition;
}

/** The parse error of a `RemoteType64` reference to an id in the reserved range. */
export function wellKnownRemoteReferenceError(id: bigint): Error {
  return new Error(`TypeDef ${id} is well-known and is referenced as LocalType64.`);
}

/**
 * Refuses a local registration that would take a well-known id or name.
 *
 * @throws Error `TypeDef id 18446744073709551361 is reserved for well-known definitions.`
 * @throws Error `TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition.`
 */
export function refuseWellKnownRegistration(id: bigint | null, name: string): void {
  if (id !== null && isWellKnownTypeDefId(id))
    throw new Error(`TypeDef id ${id} is reserved for well-known definitions.`);
  if (wellKnownTypeDefByName(name))
    throw new Error(`TypeDef name ${name} is reserved for a well-known definition.`);
}

/** @internal Binds the class of a well-known definition; called once by the module that declares it. */
export function registerWellKnownClass(id: bigint, ctor: new () => object): void {
  if (!wellKnownTypeDefById(id)) throw new Error(`TypeDef ${id} is reserved and not known here.`);
  classes.set(id, ctor);
}

const truCache = new Map<bigint, TruTypeDef>();

/** The declaration of a member of a well-known type: `46 01 FF FF FF FF FF FF FF` for `QuantizedTensor`. */
export function wellKnownTru(id: bigint): TruTypeDef {
  let tru = truCache.get(id);
  if (!tru) {
    tru = new TruTypeDef(false, resolveWellKnownTypeDef(id));
    truCache.set(id, tru);
  }
  return tru;
}

// Rule 0 of "Validation" (docs/tensor-quantized.md) goes by wire type: an integer field of a
// well-known record passes only when it was sent as an integer type. A TypeScript number has no
// type, so the record parser notes, per record, each such field that arrived as something else,
// with the value it decoded to and the bytes it arrived as. The note holds while the field still
// has that value: a field set in code afterwards is judged by value.

// ---- the note of a decoded well-known record ------------------------------------------
//
// A well-known record is validated wherever it is decoded, at any depth of a received value
// (docs/tensor-quantized.md, "Validation"). The record parser counts each one it decodes, and a
// receiver that reads the count before and after it decodes a message knows whether the message
// held one: only then does it walk the value. Two messages decoded at the same time can each see
// the other's record, which costs a walk and never misses a record.

let decodedRecords = 0;

/** @internal Notes that the parser decoded a well-known record. */
export function noteWellKnownRecord(): void {
  decodedRecords++;
}

/**
 * The number of well-known records the parser has decoded so far. A message whose decoding left
 * it unchanged holds none.
 */
export function wellKnownRecordsDecoded(): number {
  return decodedRecords;
}

/** What the record parser noted for a field that did not arrive as an integer. */
export interface WireFieldNote {
  /** The value the field decoded to. */
  readonly value: unknown;
  /** The field's TDU as it arrived, or `null` when it was written in a short form. */
  readonly bytes: Uint8Array | null;
}

const wireNotes = new WeakMap<object, Map<string, WireFieldNote>>();

const INTEGER_TDUS: ReadonlySet<number> = new Set([0x08, 0x09, 0x10, 0x11, 0x18, 0x19, 0x20, 0x21, 0x28, 0x29]);

const isIntegerTru = (tru: Tru | null | undefined): boolean =>
  tru instanceof TruPrimitive &&
  [
    TruIdentifier.UInt8,
    TruIdentifier.Int8,
    TruIdentifier.UInt16,
    TruIdentifier.Int16,
    TruIdentifier.UInt32,
    TruIdentifier.Int32,
    TruIdentifier.UInt64,
    TruIdentifier.Int64,
    TruIdentifier.UInt128,
    TruIdentifier.Int128,
  ].includes(tru.identifier);

const isIntegerListTru = (tru: unknown): boolean =>
  tru instanceof TruComposite && tru.identifier === TruIdentifier.TypedList && isIntegerTru(tru.subTypes[0]);

/**
 * Whether a field of a well-known record declared as `declared` arrived as something its
 * declaration does not allow under rule 0: an integer field as anything but an integer TDU
 * (`Int8` to `UInt64`, `Int128`, `UInt128`), a list of integers as anything but a typed list of
 * an integer type. `Null` is not judged here: the value says it. A field declared as anything
 * else is never noted.
 *
 * @param identifier the TDU identifier of the field after a short form took its type
 * @param metadata the type of a `Typed` TDU
 */
export function arrivedOutsideIntegerDeclaration(
  declared: Tru | null | undefined,
  identifier: number,
  metadata: unknown,
): boolean {
  if (identifier === 0x00) return false;
  if (isIntegerTru(declared)) return !INTEGER_TDUS.has(identifier);
  if (isIntegerListTru(declared)) return !(identifier === 0x80 && isIntegerListTru(metadata));
  return false;
}

/** @internal Notes a field of a decoded well-known record that did not arrive as an integer. */
export function noteWireField(record: object, name: string, note: WireFieldNote): void {
  let notes = wireNotes.get(record);
  if (!notes) wireNotes.set(record, (notes = new Map()));
  notes.set(name, note);
}

/**
 * @internal Gives `copy` the notes of `record`: for the copy the library makes of a record to
 * write it with heads in place of its leased tensors. A note still holds only while the field
 * of the copy holds the decoded value.
 */
export function copyWireNotes(record: object, copy: object): void {
  const notes = wireNotes.get(record);
  if (notes) wireNotes.set(copy, new Map(notes));
}

/**
 * The note of a field of a decoded well-known record, while the field still holds the value it
 * was decoded to; `undefined` for a field that arrived as an integer, that was set in code since,
 * or of a record built in code.
 */
export function wireFieldNote(record: object, name: string): WireFieldNote | undefined {
  const note = wireNotes.get(record)?.get(name);
  return note && (record as { [name: string]: unknown })[name] === note.value ? note : undefined;
}
