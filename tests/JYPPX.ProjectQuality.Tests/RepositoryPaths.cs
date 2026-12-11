using System.IO;

namespace JYPPX.ProjectQuality.Tests;

internal static class RepositoryPaths
{
    public static string Root
    {
        get
        {
            string? configuredRoot = Environment.GetEnvironmentVariable("JYPPX_TEST_REPOSITORY_ROOT");
            if (!string.IsNullOrWhiteSpace(configuredRoot))
            {
                string root = Path.GetFullPath(configuredRoot);
                if (!File.Exists(Path.Combine(root, "TensorRtSharp.sln")))
                    throw new DirectoryNotFoundException("JYPPX_TEST_REPOSITORY_ROOT does not contain TensorRtSharp.sln.");
                return root;
            }

            string directory = Directory.GetCurrentDirectory();
            while (!File.Exists(Path.Combine(directory, "TensorRtSharp.sln")))
            {
                string? parent = Directory.GetParent(directory)?.FullName;
                if (parent == null)
                {
                    throw new DirectoryNotFoundException("Unable to locate TensorRtSharp.sln from the test working directory.");
                }

                directory = parent;
            }

            return directory;
        }
    }
}
