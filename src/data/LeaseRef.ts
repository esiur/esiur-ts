import { TensorHead } from "./TensorHead.js";

/**
 * Where a leased value stands in its message (docs/tensor-arguments.md, "Where a head is
 * valid"): `argument` is the index of the argument (its place in the `Arguments` list, or its
 * key in the indexed map), `null` for the value of a `Leased` reply; `member` is the field of
 * the record or the element of the tuple that holds the head, `null` when the head is the
 * argument or the value itself.
 */
export interface LeasePosition {
  readonly argument: number | null;
  readonly member: number | null;
}

/** The position of a value that is not inside anything: the value of a `Leased` reply. */
const NOWHERE: LeasePosition = Object.freeze({ argument: null, member: null });

/**
 * A tensor that travels as a head and is served by a lease (docs/tensor-arguments.md,
 * "Concepts"): the lease id the owner allocated and the head, element type and shape.
 *
 * A composer is given one in place of a tensor it is to lease (`composeCallRequest`,
 * `composeLeasedReply`) and writes its head, collecting the ids in byte order. A reader puts
 * one where it found a head, with its position and whether the id is a return to owner (an id
 * of the receiver's own parity); later layers turn it into a handle or a loaded tensor. Nothing
 * else composes or reads one: anywhere else a head is a value that cannot be decoded.
 */
export class LeaseRef {
  /** The lease id: a non-zero `UInt32`, its low bit naming the side that allocated it. */
  readonly leaseId: number;
  /** The element type and the shape of the leased tensor. */
  readonly head: TensorHead;
  /** Where the head stands in the message that carried it; nothing for one being composed. */
  readonly position: LeasePosition;
  /**
   * True when the id is of the receiver's parity: the receiver's own lease, sent back (a
   * return to owner). Always false for a value being composed.
   */
  readonly returned: boolean;

  constructor(leaseId: number, head: TensorHead, position: LeasePosition = NOWHERE, returned = false) {
    if (!Number.isInteger(leaseId) || leaseId < 1 || leaseId > 0xffffffff)
      throw new RangeError(`A lease id is a non-zero UInt32; ${String(leaseId)} is not one.`);
    if (!(head instanceof TensorHead)) throw new TypeError("A lease stands for a tensor head.");
    this.leaseId = leaseId;
    this.head = head;
    this.position = position;
    this.returned = returned;
  }

  /** `Lease 2: Tensor<Float32>[2048,1024]`. */
  toString(): string {
    return `Lease ${this.leaseId}: ${this.head.toString()}`;
  }
}
