using System.Runtime.InteropServices;
using System.Text.Json;

namespace NoMagic;

/// <summary>
/// Reads a .safetensors file by hand. The format is simple:
///   [8 bytes]  header length N (little-endian unsigned 64-bit)
///   [N bytes]  JSON: for each tensor, its dtype, shape and byte range
///   [rest]     raw float32 numbers, back to back
/// </summary>
public sealed class SafeTensors
{
    public sealed record TensorInfo(string Name, string DType, int[] Shape, long Start, long End);

    private readonly string _path;
    private readonly long _dataStart;

    public IReadOnlyDictionary<string, TensorInfo> Tensors { get; }

    private SafeTensors(string path, long dataStart, Dictionary<string, TensorInfo> tensors)
    {
        _path = path;
        _dataStart = dataStart;
        Tensors = tensors;
    }

    public static SafeTensors Open(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));

        // Step 1: how long is the JSON header?
        ulong headerLength = reader.ReadUInt64();

        // Step 2: the header says where each tensor lives in the file.
        using var json = JsonDocument.Parse(reader.ReadBytes((int)headerLength));
        var tensors = new Dictionary<string, TensorInfo>();
        foreach (var entry in json.RootElement.EnumerateObject())
        {
            if (entry.Name == "__metadata__") continue;

            var shape = entry.Value.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray();
            var offsets = entry.Value.GetProperty("data_offsets");
            tensors[entry.Name] = new TensorInfo(
                entry.Name,
                entry.Value.GetProperty("dtype").GetString()!,
                shape,
                offsets[0].GetInt64(),
                offsets[1].GetInt64());
        }

        // Step 3: the numbers start right after the header.
        return new SafeTensors(path, 8 + (long)headerLength, tensors);
    }

    /// <summary>Reads one tensor as a flat array of floats.</summary>
    public float[] Read(string name)
    {
        var info = Tensors[name];
        if (info.DType != "F32") throw new NotSupportedException($"{name} is {info.DType}, expected F32");
        if (!BitConverter.IsLittleEndian) throw new NotSupportedException("The file stores little-endian floats.");

        var values = new float[(info.End - info.Start) / sizeof(float)];
        using var stream = File.OpenRead(_path);
        stream.Position = _dataStart + info.Start;

        // Copy the raw bytes straight into the float array: no parsing needed.
        stream.ReadExactly(MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }

    /// <summary>Reads a 2-D tensor as rows: shape [rows, cols] becomes float[rows][cols].</summary>
    public float[][] ReadMatrix(string name)
    {
        var flat = Read(name);
        var shape = Tensors[name].Shape;
        int rows = shape[0], cols = shape[1];

        var matrix = new float[rows][];
        for (int r = 0; r < rows; r++)
            matrix[r] = flat.AsSpan(r * cols, cols).ToArray();
        return matrix;
    }
}
