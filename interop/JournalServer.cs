using System.Threading.Channels;
using System.Text.Json;
using Esiur.Core;
using Esiur.Data;
using Esiur.Protocol;
using Esiur.Resource;
using Esiur.Stores;

namespace Esiur.Interop;

/// <summary>
/// Plays Delta Flow for the phone tracker journal check. A TypeScript "phone"
/// dials in and hosts sys/tracker. On every connection this server attaches
/// the phone's tracker, reads the journal after its saved cursor up to the
/// attach high watermark, acknowledges each stored page, then takes live
/// changes. The saved cursor stays in memory across connections, the way Flow
/// keeps it in DurableFlowStreamCursors.
/// </summary>
public static class JournalServer
{
    static ResourceCursor saved = default;
    static int connections;
    static readonly object outputSync = new();

    public static async Task RunAsync(ushort port, int pageSize)
    {
        var server = new EpServer { AllowUnauthorizedAccess = true, Port = port };
        var warehouse = new Warehouse();
        await warehouse.Put("sys", new MemoryStore());
        await warehouse.Put("sys/server", server);
        server.ConnectionReady += connection => _ = ReadPhoneAsync(connection, pageSize);
        await warehouse.Open();
        Write(new { type = "ready", port = server.Port });
        await Task.Delay(-1);
    }

    static async Task ReadPhoneAsync(EpConnection connection, int pageSize)
    {
        var number = Interlocked.Increment(ref connections);
        try
        {
            var tracker = await connection.Get("sys/tracker") as EpResource
                ?? throw new InvalidOperationException("The phone has no sys/tracker.");
            var definition = tracker.Instance.Definition;
            var position = definition.GetPropertyDefByName("position")
                ?? throw new InvalidOperationException("sys/tracker has no position property.");
            var acknowledge = definition.GetFunctionDefByName("acknowledge")
                ?? throw new InvalidOperationException("sys/tracker has no acknowledge function.");
            var head = tracker.Instance.Cursor;

            // Changes after the attach high watermark arrive live; hold them until
            // the journal catch-up has been stored.
            // Esiur runs continuations on the connection's receive thread: never block it.
            var live = Channel.CreateUnbounded<(ResourceCursor Cursor, object Value)>();
            tracker.Instance.PropertyModified += info =>
            {
                if (info.PropertyDef.Index == position.Index)
                    live.Writer.TryWrite((info.Cursor, info.Value));
            };

            Write(new
            {
                type = "attached",
                connection = number,
                historical = position.Historical,
                generation = head.Generation,
                head = head.Revision,
                saved = saved.Revision,
                savedGeneration = saved.Generation,
            });

            var after = saved;
            while (true)
            {
                var page = await tracker.QueryJournal(new ResourceJournalQuery
                {
                    After = after,
                    ThroughRevision = head.Revision,
                    Kind = ResourceJournalEntryKind.PropertyModified,
                    MemberIndex = position.Index,
                    Limit = pageSize,
                });
                if (page.CursorExpired)
                    Write(new
                    {
                        type = "gap",
                        connection = number,
                        after = after.Revision,
                        oldest = page.OldestAvailable.Revision,
                    });
                foreach (var entry in page.Entries)
                    Store(number, "journal", entry.Cursor, entry.Value);
                if (page.Entries.Length > 0)
                {
                    after = page.Next;
                    saved = after;
                    await AcknowledgeAsync(tracker, acknowledge, number, after);
                }
                if (!page.HasMore)
                    break;
            }
            // Nothing newer than the high watermark can be in the journal pages, so
            // the saved cursor moves to the high watermark only through stored entries.
            Write(new { type = "caught-up", connection = number, saved = saved.Revision });

            await Task.Yield();
            await foreach (var (cursor, value) in live.Reader.ReadAllAsync())
            {
                if (cursor.Generation != head.Generation || cursor.Revision <= saved.Revision)
                    continue;
                Store(number, "live", cursor, value);
                saved = cursor;
                await AcknowledgeAsync(tracker, acknowledge, number, cursor);
            }
        }
        catch (Exception exception)
        {
            Write(new { type = "error", connection = number, message = exception.ToString() });
        }
    }

    static void Store(int number, string source, ResourceCursor cursor, object value)
    {
        var record = value as IDictionary<string, object> ?? (value as Record)?.ToDictionary(x => x.Key, x => x.Value);
        Write(new
        {
            type = "entry",
            connection = number,
            source,
            generation = cursor.Generation,
            revision = cursor.Revision,
            valueType = value?.GetType().FullName,
            seq = record is null ? null : (object)Convert.ToInt32(record["seq"]),
            fixUtc = record is null ? null : (object)((DateTime)record["fixUtc"]).ToUniversalTime().ToString("O"),
            latitude = record is null ? null : (object)Convert.ToDouble(record["latitude"]),
        });
    }

    static async Task AcknowledgeAsync(EpResource tracker, Esiur.Data.Types.FunctionDef acknowledge, int number, ResourceCursor cursor)
    {
        var arguments = new Map<byte, object>
        {
            [0] = cursor.Generation.ToByteArray(),
            [1] = cursor.Revision,
        };
        var removed = await tracker._Invoke(acknowledge.Index, arguments);
        Write(new { type = "acknowledged", connection = number, revision = cursor.Revision, removed });
    }

    static void Write(object line)
    {
        lock (outputSync)
            Console.WriteLine("ESIUR-JOURNAL " + JsonSerializer.Serialize(line));
    }
}
