using Esiur.Data;
using Esiur.Data.Types;
using Esiur.Resource;
using Esiur.Security.Authority;
using Esiur.Security.Permissions;

namespace Esiur.Interop;

/// <summary>
/// A record argument of <see cref="ArgumentProbe"/>, with a nested record of its own type, a
/// 64-bit field, a nullable field, a list and a date (interop/arguments.test.ts).
/// </summary>
[Export]
public class ArgumentItem : IRecord
{
    public int Id { get; set; }
    public long Total { get; set; }
    public string? Label { get; set; }
    public int? Rank { get; set; }
    public int[] Codes { get; set; } = [];
    public DateTime When { get; set; }
    public ArgumentItem? Child { get; set; }
}

/// <summary>
/// Says what arrived for each declared argument type, so interop/arguments.test.ts can check how
/// the TypeScript client encodes arguments by their declared types. Each function answers with
/// the value as the node bound it; <c>TakeDynamic</c> says the type the wire gave.
/// </summary>
[Resource]
public partial class ArgumentProbe
{
    [Export] int level;
    [Export] string secret = "hidden";
    [Export] int locked = 1;

    int guarded;

    /// <summary>A property whose setter refuses a negative value.</summary>
    [Export]
    public int Guarded
    {
        get => guarded;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), "Guarded cannot be negative.");
            guarded = value;
        }
    }

    [Export] public string TakeInt(int value) => $"Int32:{value}";
    [Export] public string TakeLong(long value) => $"Int64:{value}";
    [Export] public string TakeULong(ulong value) => $"UInt64:{value}";
    [Export] public string TakeByte(byte value) => $"Byte:{value}";
    [Export] public string TakeShort(short value) => $"Int16:{value}";
    [Export] public string TakeFloat(float value) => $"Single:{value.ToString(System.Globalization.CultureInfo.InvariantCulture)}";
    [Export] public string TakeDouble(double value) => $"Double:{value.ToString("R", System.Globalization.CultureInfo.InvariantCulture)}";
    [Export] public string TakeNullable(int? value) => value is null ? "null" : $"Int32:{value}";
    [Export] public string TakeDate(DateTime value) => $"DateTime:{value.ToUniversalTime():O}";
    [Export] public string TakeList(int[] values) => $"Int32[]:{string.Join(",", values)}";
    [Export] public string TakeLongList(List<long> values) => $"List<Int64>:{string.Join(",", values)}";
    [Export] public string TakeNames(string[] values) => $"String[]:{string.Join(",", values)}";
    [Export] public string TakeItem(ArgumentItem item) => Describe(item);
    [Export] public string TakeItems(ArgumentItem[] items) => string.Join(";", items.Select(Describe));
    [Export] public string TakeMany(int count, long total, int? rank, int[] codes, ArgumentItem item)
        => $"{count}|{total}|{(rank is null ? "null" : rank.ToString())}|{string.Join(",", codes)}|{Describe(item)}";
    [Export] public string TakeDynamic(object? value) => value is null ? "null" : $"{value.GetType().Name}:{value}";

    [Export]
    public string Fail(string message) => throw new InvalidOperationException(message);

    /// <summary>The children this probe was given, as references: more than the pending-attach limit.</summary>
    [Export] public ArgumentChild[] Children() => children;

    ArgumentChild[] children = [];

    public void SetChildren(ArgumentChild[] value) => children = value;

    static string Describe(ArgumentItem? item)
    {
        if (item is null) return "null";
        return $"Item(Id={item.Id},Total={item.Total},Label={item.Label ?? "null"},Rank={(item.Rank is null ? "null" : item.Rank.ToString())}," +
               $"Codes=[{string.Join(",", item.Codes)}],When={item.When.ToUniversalTime():O},Child={Describe(item.Child)})";
    }
}

/// <summary>One of the many references <see cref="ArgumentProbe.Children"/> returns; each refers to the next.</summary>
[Resource]
public partial class ArgumentChild
{
    [Export] int index;
    [Export] ArgumentChild? next;
}

/// <summary>A resource whose property getter throws, so an attach to it fails.</summary>
[Resource]
public partial class BrokenProbe
{
    [Export]
    public int Value => throw new InvalidOperationException("The getter of Value threw.");
}

/// <summary>
/// The rulings of <see cref="ArgumentProbe"/>: properties may be set except <c>Locked</c>, and
/// <c>Secret</c> may not be read.
/// </summary>
public sealed class ArgumentProbePermissions : IPermissionsManager
{
    public Map<string, object> Settings { get; } = new();

    public Ruling Applicable(
        IResource resource,
        Session session,
        ActionType action,
        MemberDef member,
        object inquirer = null!)
        => action switch
        {
            ActionType.SetProperty => member?.Name == "Locked" ? Ruling.Denied : Ruling.Allowed,
            ActionType.GetProperty => member?.Name == "Secret" ? Ruling.Denied : Ruling.DontCare,
            _ => Ruling.DontCare,
        };

    public bool Initialize(Map<string, object> settings, IResource resource) => true;
}
