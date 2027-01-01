using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using Starlings.Acquisition;
using Starlings.Models.QwenChat;

return await ToolMain.RunAsync(RunAsync);

async Task<int> RunAsync()
{
    if (args is ["list"])
    {
        foreach (var b in Qwen4Bundle.All)
        {
            Console.WriteLine($"{b.Id}  {b.Runtime}  {b.Lock.TotalSize / 1073741824d:F2} GiB on disk  {string.Join(", ", b.Routes)}");
        }
        return 0;
    }

    if (args is ["verify", var id, var directory])
    {
        var bundle = Qwen4Bundle.FromId(id);
        var snapshot = ModelAssetStore.VerifyDirectory(bundle.Lock, directory);
        Console.WriteLine(snapshot.GetFilePath(bundle.EntryPoint.Path));
        return 0;
    }

    if (args is not ["ask" or "smoke", var route] ||
        !Qwen4Bundle.All.Any(b => b.Routes.Contains(route, StringComparer.Ordinal) ||
            (b.Routes.Count == 0 && b.Id == route)) ||
        !Uri.TryCreate(Environment.GetEnvironmentVariable("QWEN4_BASE_URL"), UriKind.Absolute, out var endpoint) ||
        endpoint.Scheme is not ("http" or "https") || endpoint.UserInfo.Length != 0 ||
        endpoint.AbsolutePath != "/v1/" || endpoint.Query.Length != 0 || endpoint.Fragment.Length != 0)
    {
        Console.Error.WriteLine("Usage: list | verify <bundle> <directory> | ask|smoke <route> (set QWEN4_BASE_URL ending in /v1/ and optionally QWEN4_API_KEY). ask reads stdin.");
        return 2;
    }

    bool smoke = args[0] == "smoke";
    string prompt = smoke ? "Reply with only the result of 19 times 7." : await Console.In.ReadToEndAsync();
    ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
    using var handler = new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false };
    using var client = new HttpClient(handler) { BaseAddress = endpoint, Timeout = TimeSpan.FromMinutes(7) };
    if (Environment.GetEnvironmentVariable("QWEN4_API_KEY") is { Length: > 0 } key)
    {
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
    }

    // Some local servers silently serve the loaded checkpoint for any model string.
    using var models = await client.GetFromJsonAsync<JsonDocument>("models");
    if (!models!.RootElement.GetProperty("data").EnumerateArray().Any(m => m.GetProperty("id").GetString() == route))
    {
        Console.Error.WriteLine("The server does not advertise the requested route.");
        return 1;
    }

    // Preserve the server's sampling and thinking defaults, particularly the Halogen router presets.
    // Buffer the request so even servers without chunked request support get a Content-Length.
    using var request = JsonContent.Create(new
    {
        model = route,
        messages = new[] { new { role = "user", content = prompt } },
        stream = false,
    });
    await request.LoadIntoBufferAsync();
    using var response = await client.PostAsync("chat/completions", request);
    response.EnsureSuccessStatusCode();
    using var body = await response.Content.ReadFromJsonAsync<JsonDocument>();
    var choice = body!.RootElement.GetProperty("choices")[0];
    string? answer = choice.GetProperty("message").GetProperty("content").GetString();
    if (choice.GetProperty("finish_reason").GetString() != "stop" || string.IsNullOrWhiteSpace(answer))
    {
        Console.Error.WriteLine("No complete text answer.");
        return 1;
    }
    Console.WriteLine(answer);
    return smoke && answer.Trim() != "133" ? 1 : 0;
}
