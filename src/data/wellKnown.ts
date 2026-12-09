import { TruIdentifier } from "./TruIdentifier.js";
import { TruPrimitive, TruTensor, TruTypeDef } from "./Tru.js";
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
  "910149900146510301c91008000801080208040806080708080809d1012e09010800491545736975722e5175616e7469",
  "7a656454656e736f72080152010b8824510301c90c080008010802080308040805c911080049044178697309008a0183",
  "09000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a010809000900c824c90c",
  "080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08000801080208030804",
  "0805c914080349055363616c6509008a03490aff09000900c823c90c080008010802080308040805c913080449065661",
  "6c75657309008a010109000900c822c90c080008010802080308040805c91208054905576964746809008a0108090009",
  "00c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a010109000900424242",
].join("");
/** The fixed `TypeDefInfo` of `Esiur.QuantizedTensor` as `TypeDefById` answers it: its id and signature. */
const QUANTIZED_TENSOR_ANSWER = [
  "91015b900158510301c91208000801080208040806080708080809080ad1013e09012001ffffffffffffff4915457369",
  "75722e5175616e74697a656454656e736f72080152010b8824510301c90c080008010802080308040805c91108004904",
  "4178697309008a018309000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a01",
  "0809000900c824c90c080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08",
  "0008010802080308040805c914080349055363616c6509008a03490aff09000900c823c90c0800080108020803080408",
  "05c9130804490656616c75657309008a010109000900c822c90c080008010802080308040805c9120805490557696474",
  "6809008a010809000900c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a01010900",
  "090042424220c9ca59f651860602",
].join("");
/** The signature of `Esiur.QuantizedTensor`: the hash of {@link QUANTIZED_TENSOR_CANONICAL}. */
const QUANTIZED_TENSOR_SIGNATURE = 0x2068651f659cac9n;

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
  const fields: Array<[string, TruPrimitive | TruTensor]> = [
    ["Axis", new TruPrimitive(TruIdentifier.UInt8, true)],
    ["BlockSize", new TruPrimitive(TruIdentifier.UInt32)],
    ["Packing", new TruPrimitive(TruIdentifier.UInt8)],
    ["Scale", new TruTensor(TruIdentifier.Float32, false, null)],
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
