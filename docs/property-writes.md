# Property writes

Writing a property of a remote resource sends `SetProperty`; the node answers when it applied the
write, or with an error when it refused it (a permissions manager denied it, the setter threw, the
value does not convert). No wire change: the client now reads that answer.

## Awaiting a write

```ts
await folder.setProperty("Name", "Archive"); // resolves once the node accepted it
```

`setProperty(name, value, { optimistic })` returns an `AsyncReply<void>` (a thenable) that resolves
with the node's acceptance and rejects with its error (`AsyncException`, with the node's code and
the message its `ExceptionLevel` allows).

- `optimistic: true` (the default): the local value changes at once, as with
  `proxy.Name = value`, and is rolled back if the write fails.
- `optimistic: false`: the local value changes only once the node accepted the write (the node's
  `PropertyModified` notification follows as usual).

The value is encoded by the property's declared type first (`docs/declared-types.md`); a value it
refuses throws a `DeclaredTypeError` and nothing is sent or changed.

## Assignment

`proxy.Name = value` is an optimistic write whose answer nobody awaits. It used to be discarded,
so a refused write left the wrong value showing. Now, when the node refuses or fails it:

1. the property is set back to the value it had before the write, unless a newer value arrived from
   the node or was written since (that one is kept);
2. `propertyModified` fires with the restored value and `local: "rollback"`, so `useProperty` and
   `useResource` render it;
3. `propertyWriteFailed` fires with `{ name, index, value, previous, rolledBack, error }`.

```ts
folder.propertyWriteFailed.add(({ name, error }) => toast(`Could not save ${name}: ${error.message}`));
folder.Name = "Archive";
```

The optimistic value itself is reported through `propertyModified` too, with `local: "write"`, so a
component shows it at once. Changes the node sends carry no `local`.
