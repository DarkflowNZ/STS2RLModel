using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Threading;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;

namespace SpireNetMod;

[ModInitializer(nameof(Initialize))]
public static class ModEntry
{
    private const string LogPrefix = "[SpireNetMod]";
    private static int _resolversInstalled;

    public static void Initialize()
    {
        try
        {
            string modDir = Path.GetDirectoryName(typeof(ModEntry).Assembly.Location) ?? AppContext.BaseDirectory;
            AssemblyLoadContext alc = InstallResolvers(modDir);
            string implPath = Path.Combine(modDir, "SpireNetMod.Impl.dll");
            Assembly implAsm = alc.LoadFromAssemblyPath(implPath);
            Type bootstrapType = implAsm.GetType("SpireNetMod.ModBootstrap", throwOnError: true)!;
            MethodInfo initMethod = bootstrapType.GetMethod(
                "Initialize",
                BindingFlags.Public | BindingFlags.Static,
                binder: null,
                types: new[] { typeof(string) },
                modifiers: null)
                ?? throw new MissingMethodException("SpireNetMod.ModBootstrap.Initialize(string) not found.");
            initMethod.Invoke(null, new object[] { modDir });
        }
        catch (TargetInvocationException tie)
        {
            Exception root = tie.InnerException ?? tie;
            Log.Error($"{LogPrefix} Loader failed: {root}");
            throw root;
        }
        catch (Exception ex)
        {
            Log.Error($"{LogPrefix} Loader failed: {ex}");
            throw;
        }
    }

    private static AssemblyLoadContext InstallResolvers(string modDir)
    {
        AssemblyLoadContext alc = AssemblyLoadContext.GetLoadContext(typeof(ModEntry).Assembly)
            ?? AssemblyLoadContext.Default;

        if (Interlocked.Exchange(ref _resolversInstalled, 1) != 0)
        {
            return alc;
        }

        string[] managedDirs =
        {
            modDir,
            Path.Combine(modDir, "SpireNetMod"),
        };

        string[] nativeDirs =
        {
            modDir,
            Path.Combine(modDir, "runtimes", "win-x64", "native"),
            Path.Combine(modDir, "SpireNetMod"),
            Path.Combine(modDir, "SpireNetMod", "runtimes", "win-x64", "native"),
        };

        alc.Resolving += (_, name) =>
        {
            if (string.IsNullOrEmpty(name.Name))
            {
                return null;
            }
            string dll = name.Name + ".dll";
            for (int i = 0; i < managedDirs.Length; i++)
            {
                string candidate = Path.Combine(managedDirs[i], dll);
                if (File.Exists(candidate))
                {
                    return alc.LoadFromAssemblyPath(candidate);
                }
            }
            return null;
        };

        alc.ResolvingUnmanagedDll += (_, libraryName) =>
        {
            if (string.IsNullOrEmpty(libraryName))
            {
                return IntPtr.Zero;
            }
            string fileName = libraryName.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)
                ? libraryName
                : libraryName + ".dll";
            for (int i = 0; i < nativeDirs.Length; i++)
            {
                string candidate = Path.Combine(nativeDirs[i], fileName);
                if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out IntPtr handle))
                {
                    return handle;
                }
            }
            return IntPtr.Zero;
        };

        return alc;
    }
}
