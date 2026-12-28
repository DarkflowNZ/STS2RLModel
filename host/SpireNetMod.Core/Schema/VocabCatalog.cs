using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace SpireNetMod.Core.Schema;

public sealed class VocabCategory
{
    public string Name { get; }
    public string[] Entries { get; }
    private readonly Dictionary<string, int> _index;

    public VocabCategory(string name, string[] entries)
    {
        if (entries.Length < 2 || entries[0] != "<PAD>" || entries[1] != "<UNK>")
        {
            throw new InvalidDataException($"Vocab category '{name}' must start with <PAD>, <UNK>.");
        }
        Name = name;
        Entries = entries;
        _index = new Dictionary<string, int>(entries.Length, StringComparer.Ordinal);
        for (int i = 0; i < entries.Length; i++)
        {
            if (!_index.TryAdd(entries[i], i))
            {
                throw new InvalidDataException($"Duplicate entry '{entries[i]}' in vocab category '{name}'.");
            }
        }
    }

    public int Count => Entries.Length;
    public int EmbeddingRows => ((Entries.Length + 128 + 63) / 64) * 64;

    public int Id(string name)
    {
        if (!_index.TryGetValue(name, out int id))
        {
            throw new KeyNotFoundException($"'{name}' not found in vocab category '{Name}'.");
        }
        return id;
    }

    public bool TryId(string name, out int id) => _index.TryGetValue(name, out id);
}

public sealed class VocabCatalog
{
    public int Schema { get; }
    public string GameVersion { get; }
    public int VocabVersion { get; }
    public int Hash { get; }
    private readonly Dictionary<string, VocabCategory> _categories;

    private VocabCatalog(
        int schema,
        string gameVersion,
        int vocabVersion,
        int hash,
        Dictionary<string, VocabCategory> categories)
    {
        Schema = schema;
        GameVersion = gameVersion;
        VocabVersion = vocabVersion;
        Hash = hash;
        _categories = categories;
    }

    public static VocabCatalog Load(string path)
    {
        string json = File.ReadAllText(path, Encoding.UTF8);
        return Parse(json);
    }

    public static VocabCatalog Parse(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        if (!root.TryGetProperty("categories", out JsonElement catsEl) || catsEl.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException("vocab.json missing 'categories'");
        }

        int schema = root.TryGetProperty("schema", out JsonElement sEl) ? sEl.GetInt32() : 0;
        string gameVersion = root.TryGetProperty("game_version", out JsonElement gEl) ? gEl.GetString() ?? "" : "";
        int vocabVersion = root.TryGetProperty("vocab_version", out JsonElement vEl) ? vEl.GetInt32() : 0;
        int hash = ComputeCanonicalHash(root);

        Dictionary<string, VocabCategory> categories = new Dictionary<string, VocabCategory>(StringComparer.Ordinal);
        foreach (JsonProperty prop in catsEl.EnumerateObject())
        {
            JsonElement entriesEl = prop.Value.GetProperty("entries");
            string[] entries = new string[entriesEl.GetArrayLength()];
            int idx = 0;
            foreach (JsonElement item in entriesEl.EnumerateArray())
            {
                entries[idx++] = item.GetString() ?? "";
            }
            categories[prop.Name] = new VocabCategory(prop.Name, entries);
        }

        foreach (string required in ObsSchemaV1.VocabCategories)
        {
            if (!categories.ContainsKey(required))
            {
                throw new InvalidDataException($"vocab.json missing category '{required}'");
            }
        }

        return new VocabCatalog(schema, gameVersion, vocabVersion, hash, categories);
    }

    public VocabCategory this[string category] => _categories[category];
    public bool Contains(string category) => _categories.ContainsKey(category);
    public int Size(string category) => _categories[category].Count;
    public int EmbeddingRows(string category) => _categories[category].EmbeddingRows;
    public int Id(string category, string name) => _categories[category].Id(name);
    public bool TryId(string category, string name, out int id) => _categories[category].TryId(name, out id);

    public static int ComputeCanonicalHash(JsonElement root)
    {
        using MemoryStream ms = new MemoryStream();
        JsonWriterOptions opts = new JsonWriterOptions
        {
            Indented = false,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };
        using (Utf8JsonWriter writer = new Utf8JsonWriter(ms, opts))
        {
            WriteCanonical(writer, root);
        }
        Span<byte> digest = stackalloc byte[32];
        SHA256.HashData(ms.GetBuffer().AsSpan(0, (int)ms.Length), digest);
        return BinaryPrimitives.ReadInt32LittleEndian(digest.Slice(0, 4));
    }

    private static void WriteCanonical(Utf8JsonWriter writer, JsonElement el)
    {
        switch (el.ValueKind)
        {
            case JsonValueKind.Object:
            {
                List<JsonProperty> props = new List<JsonProperty>();
                foreach (JsonProperty p in el.EnumerateObject())
                {
                    props.Add(p);
                }
                props.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
                writer.WriteStartObject();
                foreach (JsonProperty p in props)
                {
                    writer.WritePropertyName(p.Name);
                    WriteCanonical(writer, p.Value);
                }
                writer.WriteEndObject();
                break;
            }
            case JsonValueKind.Array:
            {
                writer.WriteStartArray();
                foreach (JsonElement item in el.EnumerateArray())
                {
                    WriteCanonical(writer, item);
                }
                writer.WriteEndArray();
                break;
            }
            default:
                el.WriteTo(writer);
                break;
        }
    }
}
