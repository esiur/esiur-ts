# Values sent by their declared types

A JavaScript `number` carries no width and a plain object carries no type. When the client calls
a function of a remote resource, or writes one of its properties, it knows from the resource's
TypeDef what each argument and property is declared as, and encodes the value by that type before
anything is sent. No wire change: the bytes are the ones the declared type has always had.

## Where it applies

| Call | Encoded |
| --- | --- |
| `proxy.Name(...)`, `resource.invoke(index, args)`, `invokeLeased`, generated stubs (`_Invoke`) | yes, by the node's definition |
| `proxy.Prop = v`, `setProperty`, `setResourceProperty`, `SetResourcePropertyAsync` | yes |
| `connection.staticCall(typeId, ...)`, `staticStreamCall` and their variants | when the connection holds that TypeDef (`fetchTypeDefById`), otherwise as given |
| `connection.invoke(instanceId, ...)`, `connection.invokeWith(...)`, `connection.set(...)` | no: these are the raw calls, and send values as they are |
| A relay forwarding a call (`forward: true`) | no: the node that binds the arguments judges them |

Values a node receives, and values a TypeScript node sends back (return values, events), are not
affected.

## The rules

| Declared | Given | Sent |
| --- | --- | --- |
| `Int8` … `UInt64`, `Char` | an integer `number` or a `bigint` in range | that integer type, in the fewest bytes (as .NET writes it) |
| `Int8` … `UInt64` | a fraction, `NaN`, an infinity, a value out of range | refused |
| `Int64`, `UInt64` | a `number` beyond `Number.MAX_SAFE_INTEGER` | refused: pass a `bigint` |
| `Char` | a one-character string | that UTF-16 code unit |
| `Float32` | a `number` | `Float32` |
| `Float64` | a `number` or a `bigint` with an exact double | as today |
| `Decimal` | a `number` or `bigint` | `Decimal128` |
| `Bool` | a `boolean` | as today; anything else is refused |
| a record | a plain object (`{ ... }`) | that record, each field encoded by its own declared type |
| `TypedList<T>` | an array | `TypedList<T>`, each element by `T` |
| `TypedMap<K,V>` | a `Map`, or a plain object when `K` is `String` | `TypedMap<K,V>` |
| a tuple | an array of the tuple's length | that tuple |
| a non-nullable number, `Bool`, `DateTime` or `Decimal` | `null` or `undefined` | refused |
| a nullable type, a string, a resource, a list | `null` or `undefined` | `Null` |
| `Dynamic` | anything | as today: self-describing |
| anything | a width wrapper (`i32(5)`, `u64(1n)`), a `TypedList`, a record instance, a tensor | as given |

`Date` is sent as `DateTime` and a `Uuid` as `UUID`, declared or not. Tensors keep their own
casting rules (`docs/tensor-type.md`, "Casting").

### Records are matched by exact field name

A plain object given where a record is declared has its own keys matched to the record's fields by
**exact name**, as the record's definition spells them. A record that comes from a .NET node is a
plain object with the .NET property names (`{ Id, Total, Label }`), so a record received from a
call can be sent back unchanged. A key the record does not have is refused, and the error says
which field it may have meant:

```
Argument `item` of `TakeItem` is declared Esiur.Interop.ArgumentItem, which has no field `id`
(fields are matched by exact name: did you mean `Id`?). Its fields are `Id`, `Total`, ...
```

A field the object leaves out is sent as `null`, which is refused for a non-nullable number,
boolean or date field.

## Errors

A value the declaration refuses throws a `DeclaredTypeError` (a `TypeError`) synchronously, from
the call or the assignment itself, and nothing is sent:

```
Argument `count` of `TakeInt` is declared Int32 and cannot hold 2.7: it is not an integer.
Element 1 of Argument `values` of `TakeList` is declared Int32 and cannot hold 1.5: it is not an integer.
Field `Total` of Argument `item` of `TakeItem` is declared Int64 and cannot hold 9007199254740994: it is beyond 2^53 and may have lost precision; pass a bigint.
```

`encodeDeclared(declared, value, member)` is exported for code that composes values itself.

## What .NET does with a number sent without its type

Measured against the .NET interop node (`interop/arguments.test.ts`, first case), with values sent
through `connection.invokeWith`, which applies no declaration:

- A JS integer is not sent as `Float64`: the codec writes it as `Int8`, `Int16` or `Int32`, and
  .NET widens it to the declared type. Above the `Int32` range it is written as `Float32` or
  `Float64`.
- .NET binds a floating-point value to an integer parameter with C#'s checked conversion
  (`RuntimeCaster`, `CheckedNumeric`): **a fraction is truncated towards zero without an error**
  (`2.7` binds as `2`, `-2.7` as `-2`), and only an overflow is refused ("Cannot bind the
  arguments of `TakeInt`: Arithmetic operation resulted in an overflow.").
- `NaN` is written as the `Infinity` TDU, so a `Dynamic` parameter receives positive infinity.

Encoding by the declared type moves those checks to the client, before sending, with a message that
names the argument.
