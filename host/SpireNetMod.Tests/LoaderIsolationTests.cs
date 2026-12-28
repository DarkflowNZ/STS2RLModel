using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class LoaderIsolationTests
{
    private static readonly string[] ForbiddenReferences =
    {
        "SpireNetMod.Impl",
        "SpireNetMod.Core",
        "SpireHost.Core",
        "SpireHost.Driver",
        "SpireHost.Driver.Combat",
        "SpireHost.Obs",
        "Microsoft.ML.OnnxRuntime",
        "System.Numerics.Tensors",
    };

    private static string FindLoaderDllPath()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            string candidate = Path.Combine(dir, "out", "bin", "SpireNetMod.Loader", "release", "SpireNetMod.dll");
            if (File.Exists(candidate))
            {
                return candidate;
            }
            string nested = Path.Combine(dir, "host", "out", "bin", "SpireNetMod.Loader", "release", "SpireNetMod.dll");
            if (File.Exists(nested))
            {
                return nested;
            }
            string? parent = Path.GetDirectoryName(dir);
            if (string.IsNullOrEmpty(parent) || string.Equals(parent, dir, StringComparison.Ordinal))
            {
                break;
            }
            dir = parent;
        }
        throw new FileNotFoundException("Could not locate host/out/bin/SpireNetMod.Loader/release/SpireNetMod.dll");
    }

    [Fact]
    public void LoaderAssembly_HasNoForbiddenManagedReferences()
    {
        string dllPath = FindLoaderDllPath();
        var actualRefs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        using FileStream stream = File.OpenRead(dllPath);
        using var peReader = new PEReader(stream);
        MetadataReader metadata = peReader.GetMetadataReader();

        foreach (AssemblyReferenceHandle handle in metadata.AssemblyReferences)
        {
            AssemblyReference reference = metadata.GetAssemblyReference(handle);
            actualRefs.Add(metadata.GetString(reference.Name));
        }

        foreach (string forbidden in ForbiddenReferences)
        {
            Assert.DoesNotContain(forbidden, actualRefs);
        }
    }
}
