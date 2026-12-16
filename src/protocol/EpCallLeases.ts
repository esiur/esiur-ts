import { copyWireNotes } from "../data/wellKnown.js";
import { noteReceivedRecord, receivedRecordType } from "../data/receivedRecords.js";
import { LeaseRef } from "../data/LeaseRef.js";
import { RaggedTensor } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import { TensorSource } from "../data/TensorSource.js";
import { TypedTuple } from "../data/descriptors.js";
import { isRecord } from "../resource/records.js";
import { TensorLease } from "./EpConnectionLeases.js";

// The positions of a call's arguments and of its result where a tensor may travel as a head
// (docs/tensor-arguments.md, "Where a head is valid", positions 5 to 8): the value itself, or a
// field of a record or an element of a tuple that is the value. A sender finds the tensors and
// handles there and puts what it decided in their place; a receiver puts handles or tensors
// where the reader left a `LeaseRef`.

/** A tensor or a handle where a head may be, and what is composed in its place. */
export interface LeaseSlot {
  /** What the code gave. */
  readonly value: Tensor | RaggedTensor | TensorLease | TensorSource;
  /** What stands there when the value is rebuilt: the value itself until it is decided. */
  replacement: unknown;
}

/** The slots of one value, and the value with their replacements in place. */
export interface LeasePositions {
  readonly slots: readonly LeaseSlot[];
  /**
   * The value with every slot's replacement in place. A record is copied, never changed: the
   * copy has the record's prototype and its fields as its own properties.
   */
  rebuild(): unknown;
}

function isLeasable(value: unknown): value is Tensor | RaggedTensor | TensorLease | TensorSource {
  return (
    value instanceof Tensor ||
    value instanceof RaggedTensor ||
    value instanceof TensorLease ||
    value instanceof TensorSource
  );
}

const NONE = (value: unknown): LeasePositions => ({ slots: [], rebuild: () => value });

/**
 * The slots of a value in position 5 or 7: the value when it is a tensor or a handle, the
 * elements of a `TypedTuple` and the fields of a record that are. Nothing deeper.
 *
 * @param fieldsOf the names of the fields of a record, in the order they are composed; `null`
 *   when the record is not known, which leaves it as it is
 */
export function leasePositions(
  value: unknown,
  fieldsOf: (record: object) => readonly string[] | null,
): LeasePositions {
  if (isLeasable(value)) {
    const slot: LeaseSlot = { value, replacement: value };
    return { slots: [slot], rebuild: () => slot.replacement };
  }

  if (value instanceof TypedTuple) {
    const slots = value.values.map((element): LeaseSlot | null =>
      isLeasable(element) ? { value: element, replacement: element } : null,
    );
    const present = slots.filter((slot): slot is LeaseSlot => slot !== null);
    if (present.length === 0) return NONE(value);
    return {
      slots: present,
      rebuild: () =>
        new TypedTuple(
          value.elements,
          value.values.map((element, i) => (slots[i] ? slots[i]!.replacement : element)),
        ),
    };
  }

  const received = receivedRecordType(value);
  if (received || isRecord(value)) {
    const names = fieldsOf(value as object);
    if (!names) return NONE(value);
    const bag = value as unknown as { [name: string]: unknown };
    const fields = names.map((name) => {
      const field = bag[name];
      return { name, field, slot: isLeasable(field) ? ({ value: field, replacement: field } as LeaseSlot) : null };
    });
    const present = fields.flatMap((entry) => (entry.slot ? [entry.slot] : []));
    if (present.length === 0) return NONE(value);
    return {
      slots: present,
      rebuild: () => {
        // Own data properties stand in front of the accessors a record class declares.
        const copy = Object.create(Object.getPrototypeOf(value)) as object;
        for (const { name, field, slot } of fields)
          Object.defineProperty(copy, name, {
            value: slot ? slot.replacement : field,
            writable: true,
            enumerable: true,
            configurable: true,
          });
        // A relayed built-in record keeps the fields that arrived outside their declaration.
        copyWireNotes(value as object, copy);
        if (received) noteReceivedRecord(copy, received);
        return copy;
      },
    };
  }

  return NONE(value);
}

/** The names a value's fields can be read by: its own keys and the accessors of its classes. */
function memberNames(value: object): string[] {
  const names = new Set<string>(Object.keys(value));
  for (
    let proto = Object.getPrototypeOf(value) as object | null;
    proto && proto !== Object.prototype;
    proto = Object.getPrototypeOf(proto) as object | null
  )
    for (const name of Object.getOwnPropertyNames(proto)) {
      const descriptor = Object.getOwnPropertyDescriptor(proto, name);
      if (descriptor?.get && descriptor.set) names.add(name);
    }
  return [...names];
}

/**
 * Puts what `replace` gives in place of each {@link LeaseRef} a reader left in a value of
 * position 5 or 7: the value itself, an element of a tuple (an array) or a field of a record.
 *
 * @returns the value, or what replaces it when it is a `LeaseRef`
 */
export function replaceLeaseRefs(value: unknown, replace: (ref: LeaseRef) => unknown): unknown {
  if (value instanceof LeaseRef) return replace(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) if (value[i] instanceof LeaseRef) value[i] = replace(value[i] as LeaseRef);
    return value;
  }
  if (value !== null && typeof value === "object" && !(value instanceof Tensor) && !(value instanceof RaggedTensor) && !(value instanceof Map)) {
    const bag = value as { [name: string]: unknown };
    for (const name of memberNames(value)) {
      let field: unknown;
      try {
        field = bag[name];
      } catch {
        continue;
      }
      if (field instanceof LeaseRef) bag[name] = replace(field);
    }
  }
  return value;
}
