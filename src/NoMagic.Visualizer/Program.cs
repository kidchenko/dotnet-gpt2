using NoMagic.Visualizer;
using NoMagic.Visualizer.Components;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddRazorComponents()
    .AddInteractiveServerComponents();

// One GPT-2 for the whole app: the weights are 500 MB, so every browser tab shares them.
builder.Services.AddSingleton<ModelService>();

var app = builder.Build();

// Start loading the weights now, so the first page doesn't have to wait for them.
app.Services.GetRequiredService<ModelService>();

app.UseStatusCodePagesWithReExecute("/not-found", createScopeForStatusCodePages: true);

app.MapStaticAssets();
app.MapRazorComponents<App>()
    .AddInteractiveServerRenderMode();

app.Run();
