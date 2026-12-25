namespace PorulChunker.Adapters;

/// <summary>
/// Downloads and caches only the required PorulChunker ONNX artifacts from Hugging Face Hub,
/// ensuring <c>config.json</c> is fetched so Hub download stats increment automatically.
/// </summary>
public sealed class HuggingFaceModelDownloader
{
    /// <summary>Default Hugging Face repository hosting the PorulChunker v0.1 ONNX model.</summary>
    public const string DefaultRepoId = "elavarasant/porul-chunker-v0.1";

    private static readonly HttpClient SharedHttpClient = new()
    {
        Timeout = TimeSpan.FromMinutes(10)
    };

    private readonly HttpClient _httpClient;

    /// <summary>
    /// Initialize a new <see cref="HuggingFaceModelDownloader"/>.
    /// </summary>
    public HuggingFaceModelDownloader(HttpClient? httpClient = null)
    {
        _httpClient = httpClient ?? SharedHttpClient;
    }

    /// <summary>
    /// Resolve the default OS-specific local cache directory for <paramref name="repoId"/>.
    /// </summary>
    public static string GetDefaultCacheDirectory(string repoId = DefaultRepoId)
    {
        var sanitized = repoId.Trim().Replace('/', Path.DirectorySeparatorChar);
        string baseDir;
        if (OperatingSystem.IsWindows())
        {
            var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            baseDir = string.IsNullOrWhiteSpace(localAppData)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "AppData", "Local")
                : localAppData;
        }
        else
        {
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            baseDir = Path.Combine(home, ".cache");
        }

        return Path.Combine(baseDir, "porul-chunker", "models", sanitized);
    }

    /// <summary>
    /// Download only the required artifacts (<c>config.json</c>, <c>model_int8.onnx</c> or
    /// <c>model.onnx</c>, <c>vocab.txt</c>, and <c>porul_config.json</c>) into the local cache
    /// directory and return that directory path.
    /// </summary>
    public async Task<string> EnsureModelDownloadedAsync(
        string repoId = DefaultRepoId,
        bool quantized = true,
        string? cacheDirectory = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(repoId))
        {
            throw new ArgumentException("repoId cannot be empty.", nameof(repoId));
        }

        var targetDir = string.IsNullOrWhiteSpace(cacheDirectory)
            ? GetDefaultCacheDirectory(repoId)
            : cacheDirectory;

        Directory.CreateDirectory(targetDir);

        var modelFilename = quantized ? "model_int8.onnx" : "model.onnx";
        var requiredFiles = new[]
        {
            "config.json",
            modelFilename,
            "vocab.txt",
            "porul_config.json"
        };

        foreach (var filename in requiredFiles)
        {
            var destination = Path.Combine(targetDir, filename);
            if (File.Exists(destination) && new FileInfo(destination).Length > 0)
            {
                continue;
            }

            var url = $"https://huggingface.co/{repoId.Trim('/')}/resolve/main/{filename}";
            await DownloadFileAtomicallyAsync(url, destination, cancellationToken).ConfigureAwait(false);
        }

        return targetDir;
    }

    private async Task DownloadFileAtomicallyAsync(
        string url,
        string destinationPath,
        CancellationToken cancellationToken)
    {
        var tempPath = $"{destinationPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using var response = await _httpClient.GetAsync(
                url,
                HttpCompletionOption.ResponseHeadersRead,
                cancellationToken).ConfigureAwait(false);

            response.EnsureSuccessStatusCode();

            await using (var remoteStream = await response.Content
                .ReadAsStreamAsync(cancellationToken)
                .ConfigureAwait(false))
            await using (var fileStream = new FileStream(
                tempPath,
                FileMode.Create,
                FileAccess.Write,
                FileShare.None,
                bufferSize: 81920,
                useAsync: true))
            {
                await remoteStream.CopyToAsync(fileStream, cancellationToken).ConfigureAwait(false);
            }

            File.Move(tempPath, destinationPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                try
                {
                    File.Delete(tempPath);
                }
                catch
                {
                    // Best-effort temp cleanup.
                }
            }
        }
    }
}
