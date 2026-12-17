import { composeInternal, registerComposer } from "../data/Codec.js";
import * as DC from "../data/DC.js";
import { Tdu } from "../data/Tdu.js";
import { TduIdentifier } from "../data/TduIdentifier.js";
import type { IResource } from "./IResource.js";
import type { Warehouse } from "./Warehouse.js";

interface RemoteResourceLike extends IResource {
  connection?: unknown;
  instanceId?: number;
}

/** True for objects implementing Esiur's resource lifecycle surface. */
export function isResource(value: unknown): value is IResource {
  if (value == null || typeof value !== "object") return false;
  const candidate = value as Partial<IResource>;
  return (
    typeof candidate.handle === "function" &&
    typeof candidate.destroy === "function" &&
    typeof candidate.addDestroyHandler === "function" &&
    typeof candidate.removeDestroyHandler === "function"
  );
}

let refusing = 0;

/**
 * Composes a value for the caller of a function. A resource of another node that this node has
 * not put in its warehouse has no id here under which the caller could attach it: it fails the
 * composition, where a property or an event holds `null` for it.
 */
export function refusingUnheldResources<T>(compose: () => T): T {
  refusing++;
  try {
    return compose();
  } finally {
    refusing--;
  }
}

/**
 * Compose an IResource reference using the same ownership direction as dotnet:
 * a proxy owned by the destination connection is LocalResource; a resource
 * hosted by this Warehouse is RemoteResource.
 */
export function resourceCompose(
  value: IResource,
  _warehouse: Warehouse,
  connection: unknown,
): Tdu {
  const remote = value as RemoteResourceLike;
  const isLocalToPeer = remote.connection != null && remote.connection === connection;
  const instanceId = isLocalToPeer ? remote.instanceId : value.instance?.id;

  const isRemote = remote.connection != null && remote.instanceId != null;
  if (refusing > 0 && isRemote && !isLocalToPeer && value.instance == null)
    throw new Error("A resource of another node cannot be passed on: this node has not put it in its warehouse.");

  if (
    instanceId == null ||
    !Number.isInteger(instanceId) ||
    instanceId < 0 ||
    instanceId > 0xffff_ffff ||
    (!isLocalToPeer && value.instance?.isDestroyed)
  ) return composeInternal(null);

  return resourceReference(instanceId, isLocalToPeer);
}

function resourceReference(instanceId: number, local: boolean): Tdu {
  if (instanceId <= 0xff)
    return new Tdu(
      local ? TduIdentifier.LocalResource8 : TduIdentifier.RemoteResource8,
      Uint8Array.of(instanceId),
      1,
    );

  if (instanceId <= 0xffff)
    return new Tdu(
      local ? TduIdentifier.LocalResource16 : TduIdentifier.RemoteResource16,
      DC.uint16ToBytes(instanceId),
      2,
    );

  return new Tdu(
    local ? TduIdentifier.LocalResource32 : TduIdentifier.RemoteResource32,
    DC.uint32ToBytes(instanceId),
    4,
  );
}

/** Compose a homogeneous resource collection with the protocol ResourceList tag. */
export function resourceListCompose(
  values: readonly IResource[],
  warehouse: Warehouse,
  connection: unknown,
): Tdu {
  const content = DC.merge(
    ...values.map((value) => resourceCompose(value, warehouse, connection).composed),
  );
  return new Tdu(TduIdentifier.ResourceList, content, content.length);
}

registerComposer((value, warehouse, connection) => {
  if (isResource(value))
    return resourceCompose(value, warehouse as Warehouse, connection);
  if (Array.isArray(value) && value.length > 0 && value.every(isResource))
    return resourceListCompose(value, warehouse as Warehouse, connection);
  return undefined;
});
