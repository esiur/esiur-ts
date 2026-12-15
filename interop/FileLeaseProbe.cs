using System.Security.Cryptography;
using Esiur.Core;
using Esiur.Data;
using Esiur.Protocol;
using Esiur.Resource;

namespace Esiur.Interop;

/// <summary>
/// Files as leased <c>UInt8</c> tensors (esiur-dotnet docs/file-transfer.md), with what the
/// library has today: a <see cref="TensorLease{T}"/> parameter read region by region to a temp
/// file, and a large in-memory result. The TypeScript side is interop/file-transfer.test.ts.
/// FileProbe.cs, at sys/files, is the node of esiur-dotnet docs/file-transfer.md as it is.
/// </summary>
[Resource]
public partial class FileLeaseProbe
{
    /// <summary>The upload limit, checked from the head before any region is read.</summary>
    public const int MaximumUpload = 50 * 1024 * 1024;

    /// <summary>Bytes per region read, the library's default chunk.</summary>
    const int RegionBytes = 1024 * 1024;

    static readonly string Folder = Path.Combine(Path.GetTempPath(), "esiur-interop-uploads");

    int started;
    string lastOutcome = "";

    /// <summary>
    /// "owned:held", the leases the caller's connection has on this node: what it owns and what
    /// it holds. The tables are internal to the library, so they are read by reflection; test use only.
    /// </summary>
    [Export]
    public string Leases(EpConnection sender)
    {
        const System.Reflection.BindingFlags Internal = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var tables = typeof(EpConnection).GetProperty("LeaseTables", Internal)!.GetValue(sender)!;
        int Count(string name) => (int)tables.GetType().GetProperty(name, Internal)!.GetValue(tables)!;
        return $"{Count("OwnedCount")}:{Count("HeldCount")}";
    }

    /// <summary>Uploads whose function ran.</summary>
    [Export]
    public int Started() => Volatile.Read(ref started);

    /// <summary>How the last upload ended: <c>stored</c>, or <c>failed:</c> and the reason.</summary>
    [Export]
    public string LastOutcome() => Volatile.Read(ref lastOutcome);

    /// <summary>Upload files still on disk: none once every upload has ended.</summary>
    [Export]
    public int FilesLeft() => Directory.Exists(Folder) ? Directory.GetFiles(Folder).Length : 0;

    /// <summary>
    /// Copies the lease to a temp file one region at a time, then answers its length and SHA-256
    /// as <c>length:hex</c>. The file is removed afterwards, and on any failure.
    /// </summary>
    [Export]
    public async AsyncReply<string> Upload(string name, [MaximumBytes(MaximumUpload)] TensorLease<byte> content)
    {
        Interlocked.Increment(ref started);
        Directory.CreateDirectory(Folder);
        var path = Path.Combine(Folder, $"{Guid.NewGuid():N}-{Path.GetFileName(name)}");
        var length = content.Head.Shape.Count == 1 ? content.Head.Shape[0] : -1;
        try
        {
            if (length < 0)
                throw new InvalidOperationException("An upload is a rank-1 UInt8 tensor.");
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            await using (var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 16, useAsync: true))
            {
                for (var offset = 0; offset < length; offset += RegionBytes)
                {
                    var size = Math.Min(RegionBytes, length - offset);
                    var region = await content.GetRegion(new[] { offset }, new[] { size });
                    var bytes = region.Span.ToArray();
                    hash.AppendData(bytes);
                    await file.WriteAsync(bytes);
                }
            }
            var written = new FileInfo(path).Length;
            Volatile.Write(ref lastOutcome, "stored");
            return $"{written}:{Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant()}";
        }
        catch (Exception error)
        {
            Volatile.Write(ref lastOutcome, $"failed:{Describe(error)}");
            throw;
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// A <c>UInt8</c> tensor of <paramref name="length"/> bytes held in memory, byte i being
    /// <c>(i ^ (i >> 8) ^ (i >> 16)) &amp; 0xFF</c>: above the limits, the node leases it.
    /// </summary>
    [Export]
    public Tensor<byte> Bytes(int length)
    {
        var result = new Tensor<byte>(length);
        var span = result.Span;
        for (var i = 0; i < length; i++)
            span[i] = (byte)(i ^ (i >> 8) ^ (i >> 16));
        return result;
    }

    static string Describe(Exception error)
        => error is AsyncException remote ? $"{remote.Code}" : error.GetType().Name;
}
