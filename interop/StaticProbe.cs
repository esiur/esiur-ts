using Esiur.Resource;

namespace Esiur.Interop;

// Static functions across runtimes (interop/static.test.ts): called by name on a proxy, by type id,
// and through a resource.
//
//   Twice(value: Int32): Int32          value * 2.
//   Count(count: Int32): stream of Int32  A pull stream of 1 to count.
//   Plain(value: Int32): Int32          value + 1, a function of the instance.
[Resource]
public partial class StaticProbe
{
    [Export]
    public static int Twice(int value) => value * 2;

    [Export]
    public static async IAsyncEnumerable<int> Count(int count)
    {
        for (var i = 1; i <= count; i++)
        {
            await Task.Yield();
            yield return i;
        }
    }

    [Export]
    public int Plain(int value) => value + 1;
}
