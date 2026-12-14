import { castToDeclared, declaredMember, isCastDeclaration } from "../data/TensorCast.js";
import type { EventTemplate, FunctionTemplate, PropertyTemplate } from "./template.js";
import { encodeDeclared } from "./declaredEncoding.js";

/**
 * The tensor casting rules and the shape validation of docs/tensor-type.md at
 * the four places a value meets the declaration of a member: a function
 * argument, a property, an event argument and a return value. Each returns the
 * value to use and throws a `TensorDeclarationError` naming the member when the
 * declaration refuses it. Members are named as the TypeDef has them.
 *
 * `receive` is true for a value that arrived from the peer and false for one
 * about to be sent.
 */

function memberIndex(key: unknown): number {
  if (typeof key === "number") return key;
  if (typeof key === "bigint") return Number(key);
  if (key != null && typeof key === "object" && "value" in key)
    return memberIndex((key as { value: unknown }).value);
  return NaN;
}

/**
 * Cast the arguments of a call. `args` is in any of the forms a call takes: an
 * array in declaration order, a map by argument index, or a single first
 * argument. The same form is returned, and `args` itself when nothing changed.
 */
export function castArguments(fn: FunctionTemplate, args: unknown, receive = false): unknown {
  const declared = fn.args;
  if (args == null || !declared.some((argument) => isCastDeclaration(argument.type))) return args;

  const one = (index: number, value: unknown): unknown => {
    const argument = Number.isInteger(index) ? declared[index] : undefined;
    // A variadic argument collects what follows it; its declaration is not one value's.
    if (!argument || argument.variadic) return value;
    return castToDeclared(
      argument.type,
      value,
      () => declaredMember.argument(argument.name, fn.name),
      receive,
    );
  };

  if (Array.isArray(args)) {
    let result: unknown[] | undefined;
    for (let i = 0; i < args.length && i < declared.length; i++) {
      const value = one(i, args[i]);
      if (value !== args[i]) (result ??= args.slice())[i] = value;
    }
    return result ?? args;
  }

  if (args instanceof Map) {
    let result: Map<unknown, unknown> | undefined;
    for (const [key, item] of args) {
      const value = one(memberIndex(key), item);
      if (value !== item) (result ??= new Map(args)).set(key, value);
    }
    return result ?? args;
  }

  return one(0, args);
}

/**
 * Encode the arguments of a call about to be sent by the types `fn` declares
 * (docs/declared-types.md): numbers to the declared width, plain objects to the declared record,
 * arrays to the declared typed list. `args` is in any of the forms a call takes, and the same
 * form is returned. A value the declaration refuses throws a `DeclaredTypeError` naming the
 * argument. Apply after {@link castArguments}.
 */
export function encodeArguments(fn: FunctionTemplate, args: unknown): unknown {
  const declared = fn.args;
  if (args == null || declared.length === 0) return args;

  const one = (index: number, value: unknown): unknown => {
    const argument = Number.isInteger(index) ? declared[index] : undefined;
    if (!argument || argument.variadic) return value;
    // An optional argument left out is not sent as null.
    if (value === undefined && argument.optional) return value;
    return encodeDeclared(argument.type, value, () => declaredMember.argument(argument.name, fn.name));
  };

  if (Array.isArray(args)) {
    let result: unknown[] | undefined;
    for (let i = 0; i < args.length && i < declared.length; i++) {
      const value = one(i, args[i]);
      if (value !== args[i]) (result ??= args.slice())[i] = value;
    }
    return result ?? args;
  }

  if (args instanceof Map) {
    let result: Map<unknown, unknown> | undefined;
    for (const [key, item] of args) {
      const value = one(memberIndex(key), item);
      if (value !== item) (result ??= new Map(args)).set(key, value);
    }
    return result ?? args;
  }

  return one(0, args);
}

/** As {@link encodeArguments}, for a value about to be written to the property `property`. */
export function encodePropertyValue(property: PropertyTemplate, value: unknown): unknown {
  return encodeDeclared(property.valueType, value, () => declaredMember.property(property.name));
}

/** Cast a value of the property `property`. */
export function castPropertyValue(property: PropertyTemplate, value: unknown, receive = false): unknown {
  return castToDeclared(
    property.valueType,
    value,
    () => declaredMember.property(property.name),
    receive,
  );
}

/** Cast the argument of an occurrence of the event `event`, about to be sent. */
export function castEventValue(event: EventTemplate, value: unknown): unknown {
  return castToDeclared(event.argType, value, () => declaredMember.event(event.name));
}

/** Cast what the function `fn` returned, about to be sent. */
export function castReturnValue(fn: FunctionTemplate, value: unknown): unknown {
  return castToDeclared(fn.returnType, value, () => declaredMember.returnValue(fn.name));
}
