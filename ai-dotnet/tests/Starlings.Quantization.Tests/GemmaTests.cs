using System.Text.Json;
using Starlings.Ht4;
using Starlings.Weights;

namespace Starlings.Quantization.Tests;

public sealed class GemmaTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void UnifiedHasSharedGlobalKvAndOneTiedHead(bool group32)
    {
        var profile = Gemma4Unified.Profile(group32, [1, 106, 50]);
        var shapes = profile.Tensors().ToDictionary(t => t.Name);
        Assert.Equal(677, shapes.Count);
        Assert.Equal(328, shapes.Values.Count(t => t.Quantized));
        Assert.False(shapes.ContainsKey("lm_head.weight"));
        Assert.Equal(3840, shapes["model.embed_tokens.weight"].Columns);
        Assert.Equal(2240, shapes["model.vision_embedder.pos_embedding"].Rows);
        Assert.Equal(6912, shapes["model.vision_embedder.patch_dense.weight"].Columns);
        Assert.Equal(640, shapes["model.embed_audio.embedding_projection.weight"].Columns);
        for (int i = 0; i < 48; i++)
        {
            string root = FormattableString.Invariant($"model.layers.{i}.self_attn.");
            bool global = (i + 1) % 6 == 0;
            Assert.Equal(global ? 8192 : 4096, shapes[root + "q_proj.weight"].Rows);
            Assert.Equal(global ? 512 : 2048, shapes[root + "k_proj.weight"].Rows);
            Assert.Equal(global ? 512 : 256, shapes[root + "k_norm.weight"].Rows);
            Assert.Equal(!global, shapes.ContainsKey(root + "v_proj.weight"));
        }

        Assert.Throws<InvalidDataException>(() => (profile with { HeadSize = 128 }).Validate());
        Assert.Throws<InvalidDataException>(() => (profile with { Tied = false }).Validate());
        Assert.Throws<InvalidDataException>(() => (profile with { Layers = 47 }).Validate());
        Assert.Throws<InvalidDataException>(() => (profile with { StopIds = [] }).Validate());
    }

    [Fact]
    public void RejectsProcessorsThatChangeSoftTokenCountsOrRescaling()
    {
        const string Processor = """
            {
              "processor_class":"Gemma4UnifiedProcessor","image_seq_length":280,
              "audio_ms_per_token":40,"audio_seq_length":750,
              "feature_extractor":{"sampling_rate":16000,"audio_samples_per_token":640,
                "padding_side":"right","padding_value":0},
              "image_processor":{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280,
                "resample":3,"do_convert_rgb":true,"do_resize":true,"do_rescale":true,
                "rescale_factor":0.00392156862745098,"do_normalize":false},
              "video_processor":{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":70,
                "resample":3,"do_convert_rgb":true,"do_resize":true,"do_rescale":true,
                "rescale_factor":0.00392156862745098,"do_normalize":true,"image_mean":[0,0,0],"image_std":[1,1,1]}
            }
            """;
        GemmaConfig.ValidateProcessor(JsonElement.Parse(Processor));
        foreach (var (original, changed) in new[] { ("16000", "8000"), ("640", "320"), ("280", "560"), ("[1,1,1]", "[1,2,1]") })
        {
            var invalid = JsonElement.Parse(Processor.Replace(original, changed, StringComparison.Ordinal));
            Assert.Throws<InvalidDataException>(() => GemmaConfig.ValidateProcessor(invalid));
        }
    }

    [Fact]
    public void WaveformIsPaddedOnceAndRenderedWithBoundaries()
    {
        var samples = new float[641];
        samples[0] = -1;
        samples[640] = 0.25f;
        var audio = GemmaMedia.Audio(samples);
        samples[640] = 1;
        Assert.Equal(2, audio.Count);
        Assert.Equal(1280, audio.Features.Length);
        Assert.Equal(-1f, audio.Features[0]);
        Assert.Equal(0.25f, audio.Features[640]);
        Assert.False(audio.Features[641..].ContainsAnyExcept(0f));
        Assert.Equal("<|audio><|audio|><|audio|><audio|>", audio.Render());
        Assert.Equal(1, GemmaMedia.Audio(new float[640]).Count);
        Assert.Throws<ArgumentException>(() => GemmaMedia.Audio([float.NaN]));
        Assert.Throws<ArgumentException>(() => GemmaMedia.Audio([1.01f]));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaMedia.Audio([]));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaMedia.Audio(new float[480001]));
    }

    [Fact]
    public void RgbGridIsRowMajorWithDifferentVideoBudget()
    {
        const int W = 20 * 48, H = 14 * 48;
        byte[] rgb = new byte[W * H * 3];
        rgb[0] = 255;
        rgb[(48 * 3) + 1] = 255;
        rgb[(48 * 3 * W) + 2] = 255;
        var image = GemmaMedia.Image(rgb, W, H);
        Assert.Equal(image.Render(), GemmaMedia.RenderImage(W, H));
        Assert.Equal(20, image.Columns);
        Assert.Equal(280, image.Count);
        Assert.Equal(1f, image.Features[0]);
        Assert.Equal(1f, image.Features[6913]);
        Assert.Equal(1f, image.Features[(20 * 6912) + 2]);
        Assert.StartsWith("<|image><|image|>", image.Render(), StringComparison.Ordinal);
        Assert.EndsWith("<|image|><image|>", image.Render(), StringComparison.Ordinal);
        var video = GemmaMedia.VideoFrame(rgb, W, H, TimeSpan.FromMilliseconds(62501));
        Assert.Equal(video.Render(), GemmaMedia.RenderImage(W, H, video.Timestamp));
        Assert.Equal(10, video.Columns);
        Assert.Equal(70, video.Count);
        Assert.StartsWith("01:02 <|image><|video|>", video.Render(), StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => GemmaMedia.RenderImage(W, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaMedia.RenderImage(W, H, TimeSpan.FromSeconds(-1)));
        Assert.Throws<ArgumentException>(() => GemmaMedia.Image(rgb, H, W - 1));
        Assert.Throws<ArgumentException>(() => GemmaMedia.Image([], 0, W));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaMedia.VideoFrame(rgb, W, H, TimeSpan.FromSeconds(-1)));
    }
}
