import { composeInternal } from "../data/Codec.js";
import { Tdu } from "../data/Tdu.js";
import { TduIdentifier } from "../data/TduIdentifier.js";
import { RaggedTensor } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import { TensorHead } from "../data/TensorHead.js";
import { t, typedList } from "../data/descriptors.js";
import { u16, u32, u64 } from "../data/widths.js";
import { EpPacketNotification } from "../net/packets/EpPacketNotification.js";
import type { PropertyModificationInfo } from "../resource/Instance.js";
import type { ResourceCursor } from "../resource/ResourceCursor.js";

/**
 * The notification of a property modification whose value is a tensor or a
 * region of one (docs/tensor-type.md, "Composing once"). Its bytes are the
 * same on every connection: the resource id is the node's instance id, the
 * cursor, time and index are shared, and a tensor holds nothing that is
 * relative to a connection. So the packet is composed once, on first use,
 * straight into a buffer of its final size, and every connection queues that
 * same buffer. The buffer is never changed after it is composed.
 *
 * A peer whose limits the elements pass is sent the same notification with a head in place of
 * the elements (docs/tensor-large.md, "Node: head or inline"). That packet has the same bytes
 * on every connection too, so a modification has at most two shared packets, each composed on
 * first use.
 *
 * @internal
 */
export class SharedPropertyPacket {
  private packet?: Uint8Array;
  private headPacket?: Uint8Array;

  /**
   * @param tensor the whole value, or the elements of the region; a head when this node holds
   *   no elements itself, as a relay of an unloaded tensor does. A ragged value is a whole value
   *   only (docs/tensor-ragged.md, "Notifications and delivery").
   * @param offset where the region starts; `undefined` for a whole value
   * @param baseAge the age the property had before a region update; not sent with a whole value
   */
  constructor(
    private readonly resourceId: number,
    private readonly index: number,
    private readonly tensor: Tensor | RaggedTensor | TensorHead,
    private readonly offset: readonly number[] | undefined,
    private readonly cursor: ResourceCursor,
    private readonly recordedAt: Date,
    private readonly baseAge: number | bigint = 0,
    private readonly warehouse: unknown = null,
  ) {}

  /** Whether the packet is a region update and not a whole value. */
  get isRegion(): boolean {
    return this.offset !== undefined;
  }

  /** Whether there are no elements to send: this node holds a head itself. */
  get headOnly(): boolean {
    return this.tensor instanceof TensorHead;
  }

  /** Bytes the receiver allocates for the elements. */
  get elementBytes(): number {
    return this.tensor instanceof TensorHead
      ? this.tensor.byteLength
      : this.tensor instanceof RaggedTensor
        ? this.tensor.values.data.byteLength
        : this.tensor.data.byteLength;
  }

  /**
   * Whether the offsets of a ragged value, which travel inline as a head too, fit the peer: at
   * most the smaller of its allocation limit and half its packet limit (docs/tensor-ragged.md,
   * "Properties, heads and loading"). A property whose offsets do not fit is unfit. Always true
   * for a tensor. Zero means no limit.
   */
  offsetsFit(allocationLimit: number, packetLimit: number): boolean {
    const offsets =
      this.tensor instanceof RaggedTensor
        ? this.tensor.offsetBytes
        : this.tensor instanceof TensorHead
          ? (this.tensor.ragged?.contentLength ?? 0)
          : 0;
    if (allocationLimit > 0 && offsets > allocationLimit) return false;
    return !(packetLimit > 0 && offsets > Math.floor(packetLimit / 2));
  }

  /**
   * Whether a connection receives the head and not the elements: this node holds no elements,
   * or the elements pass the node's inline limit or what the peer advertised
   * (docs/tensor-large.md, "Node: head or inline"). Zero means no limit.
   *
   * @param inlineLimit the node's own bound on a tensor sent with its elements
   * @param allocationLimit what the peer accepts in one value
   * @param packetLimit what the peer accepts in one packet
   */
  needsHead(inlineLimit: number, allocationLimit: number, packetLimit: number): boolean {
    if (this.tensor instanceof TensorHead) return true;

    // A ragged value is sized by its content length, offsets and elements.
    const elements = this.elementBytes;
    const bytes = this.tensor instanceof RaggedTensor ? this.tensor.contentLength : elements;
    // A tensor or a ragged value without elements has no head; it travels as it is.
    if (elements === 0) return false;
    if (inlineLimit > 0 && bytes > inlineLimit) return true;
    if (bytes > 0x7fffffff - 4096) return true;
    if (allocationLimit > 0 && bytes > allocationLimit) return true;
    if (packetLimit > 0 && bytes + 4096 > packetLimit) return this.get().length - 1 > packetLimit;
    return false;
  }

  /**
   * The same notification with a head in place of the elements, for a peer whose limits the
   * elements pass. Composed on first use; the same on every connection.
   */
  getHead(): Uint8Array {
    if (this.headPacket) return this.headPacket;

    const head = this.tensor instanceof TensorHead ? this.tensor : TensorHead.of(this.tensor);
    const parts = SharedPropertyPacket.head(
      this.resourceId,
      this.cursor,
      this.recordedAt,
      this.index,
      this.offset,
      this.baseAge,
    ).map((argument) => composeInternal(argument, this.warehouse, null).composed);
    parts.push(head.compose());

    let listLength = 0;
    for (const part of parts) listLength += part.length;
    const listHeader = Tdu.header(TduIdentifier.List, listLength);

    const packet = new Uint8Array(1 + listHeader.length + listLength);
    let position = 0;
    packet[position++] =
      0x20 |
      ((this.offset !== undefined
        ? EpPacketNotification.PropertyRegionModified
        : EpPacketNotification.PropertyModified) &
        0x1f);
    packet.set(listHeader, position);
    position += listHeader.length;
    for (const part of parts) {
      packet.set(part, position);
      position += part.length;
    }

    return (this.headPacket = packet);
  }

  /** Arguments of the notification: what a peer counts against its limit on the items of a list. */
  get argumentCount(): number {
    return this.offset !== undefined ? 8 : 6;
  }

  /** Depth of the deepest type descriptor in the packet: the list of the offset, or the tensor. */
  get typeMetadataDepth(): number {
    return this.offset !== undefined ? 2 : 1;
  }

  /**
   * The packet, composed on the first call. The first call is made while the
   * modification is being raised, so the elements are those of that revision
   * even when the tensor is changed in place afterwards.
   */
  get(): Uint8Array {
    const tensor = this.tensor;
    if (tensor instanceof TensorHead) return this.getHead();
    return (this.packet ??= SharedPropertyPacket.compose(
      this.offset !== undefined
        ? EpPacketNotification.PropertyRegionModified
        : EpPacketNotification.PropertyModified,
      SharedPropertyPacket.head(
        this.resourceId,
        this.cursor,
        this.recordedAt,
        this.index,
        this.offset,
        this.baseAge,
      ),
      tensor,
      this.warehouse,
    ).packet);
  }

  /**
   * The arguments before the value, with the widths the protocol gives them:
   * ResourceId (UInt32), Generation (16 bytes), Revision (UInt64), RecordedAt,
   * Index (UInt16, narrowed) and, for a region, Base (UInt64, written as Revision is) and
   * Offset (a list of UInt32).
   */
  static head(
    resourceId: number,
    cursor: ResourceCursor,
    recordedAt: Date,
    index: number,
    offset?: readonly number[],
    baseAge: number | bigint = 0,
  ): unknown[] {
    const head: unknown[] = [
      u32(resourceId),
      cursor.generation.data,
      u64(cursor.revision),
      recordedAt,
      u16(index),
    ];
    if (offset !== undefined) head.push(u64(BigInt(baseAge)), typedList(t.u32, [...offset]));
    return head;
  }

  /**
   * Compose a notification whose arguments are `head` followed by one tensor or ragged value.
   * The result equals what the general composer gives for the same arguments;
   * the difference is that the elements are copied once, from the tensor into
   * their place in the packet.
   */
  static compose(
    action: EpPacketNotification,
    head: readonly unknown[],
    tensor: Tensor | RaggedTensor,
    warehouse: unknown = null,
  ): { packet: Uint8Array; elementOffset: number } {
    const parts = head.map((argument) => composeInternal(argument, warehouse, null).composed);
    let prefixLength = 0;
    for (const part of parts) prefixLength += part.length;

    const metadata = tensor.descriptor.compose();
    const elements = tensor instanceof RaggedTensor ? tensor.contentBytes() : tensor.toBytes();

    const tensorLength = metadata.length + elements.length;
    const tensorHeader = Tdu.header(TduIdentifier.Typed, tensorLength);
    const listLength = prefixLength + tensorHeader.length + tensorLength;
    const listHeader = Tdu.header(TduIdentifier.List, listLength);

    const packet = new Uint8Array(1 + listHeader.length + listLength);
    let position = 0;

    // Notification, with a TDU, and the action in the low five bits.
    packet[position++] = 0x20 | (action & 0x1f);
    packet.set(listHeader, position);
    position += listHeader.length;
    for (const part of parts) {
      packet.set(part, position);
      position += part.length;
    }
    packet.set(tensorHeader, position);
    position += tensorHeader.length;
    packet.set(metadata, position);
    position += metadata.length;
    packet.set(elements, position);

    return { packet, elementOffset: position };
  }
}

interface SharedModification {
  /** The value in the form it travels in: what the declaration of the property makes of it. */
  wire: unknown;
  /** The one packet of the modification, or `null` when its value is composed for each connection. */
  shared: SharedPropertyPacket | null;
}

const modifications = new WeakMap<PropertyModificationInfo, SharedModification>();

/**
 * What every connection sends for one modification. A value that is a tensor,
 * or a region of one, has a shared packet; every other value is composed for
 * each connection, because it may hold a resource reference, which is encoded
 * relative to the connection.
 *
 * @param wireValue gives the wire form of the whole value; called once per modification
 * @internal
 */
export function sharedModification(
  info: PropertyModificationInfo,
  wireValue: () => unknown,
): SharedModification {
  let modification = modifications.get(info);
  if (modification) return modification;

  const instance = info.resource.instance;
  let wire: unknown;
  let shared: SharedPropertyPacket | null = null;

  if (instance && info.head) {
    // A relay passes on what it received without elements.
    shared = new SharedPropertyPacket(
      instance.id,
      info.property.index,
      info.head,
      info.regionOffset,
      info.cursor,
      info.recordedAt,
      info.baseAge,
      instance.warehouse,
    );
  } else if (instance && info.region && !info.regions) {
    shared = new SharedPropertyPacket(
      instance.id,
      info.property.index,
      info.region.value,
      info.region.offset,
      info.cursor,
      info.recordedAt,
      info.baseAge,
      instance.warehouse,
    );
  } else {
    wire = wireValue();
    if (instance && (wire instanceof Tensor || wire instanceof RaggedTensor || wire instanceof TensorHead))
      shared = new SharedPropertyPacket(
        instance.id,
        info.property.index,
        wire,
        undefined,
        info.cursor,
        info.recordedAt,
        0,
        instance.warehouse,
      );
  }

  modification = { wire, shared };
  modifications.set(info, modification);
  return modification;
}
