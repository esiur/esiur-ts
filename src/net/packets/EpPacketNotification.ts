/** Notification actions, in the low 5 bits of the header (port of C# `EpPacketNotification`). */
export enum EpPacketNotification {
  // Invoke
  PropertyModified = 0x0,
  EventOccurred = 0x1,
  /** A part of a tensor property (docs/tensor-type.md, "Region updates"). */
  PropertyRegionModified = 0x2,
  // Manage
  ResourceDestroyed = 0x8,
  ResourceReassigned = 0x9,
  ResourceMoved = 0xa,
  SystemFailure = 0xb,
  /** Leases that end, and why; see docs/tensor-arguments.md. */
  LeaseEnded = 0xc,
}
