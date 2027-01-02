using System.Collections.Immutable;
using System.Text.Json;
using Starlings.Weights;

namespace Starlings.Ht4;

internal static class GemmaConfig
{
    // GemmaMedia implements one fixed processor. Reject incompatible source
    // metadata here instead of misinterpreting the media after deployment.
    internal static void ValidateProcessor(JsonElement processor)
    {
        static bool Image(JsonElement p, int budget) =>
            p.GetProperty("patch_size").GetInt32() == 16 && p.GetProperty("pooling_kernel_size").GetInt32() == 3 &&
            p.GetProperty("max_soft_tokens").GetInt32() == budget && p.GetProperty("resample").GetInt32() == 3 &&
            p.GetProperty("do_convert_rgb").GetBoolean() && p.GetProperty("do_resize").GetBoolean() &&
            p.GetProperty("do_rescale").GetBoolean() && p.GetProperty("rescale_factor").GetSingle() == 1f / 255 &&
            (!p.GetProperty("do_normalize").GetBoolean() ||
                (p.GetProperty("image_mean").EnumerateArray().Select(v => v.GetSingle()).SequenceEqual([0f, 0f, 0f]) &&
                 p.GetProperty("image_std").EnumerateArray().Select(v => v.GetSingle()).SequenceEqual([1f, 1f, 1f])));

        var audio = processor.GetProperty("feature_extractor");
        if (processor.GetProperty("processor_class").GetString() != "Gemma4UnifiedProcessor" ||
            processor.GetProperty("image_seq_length").GetInt32() != 280 ||
            !Image(processor.GetProperty("image_processor"), 280) || !Image(processor.GetProperty("video_processor"), 70) ||
            processor.GetProperty("audio_ms_per_token").GetInt32() != 40 ||
            processor.GetProperty("audio_seq_length").GetInt32() != 750 ||
            audio.GetProperty("sampling_rate").GetInt32() != 16000 ||
            audio.GetProperty("audio_samples_per_token").GetInt32() != 640 ||
            audio.GetProperty("padding_side").GetString() != "right" || audio.GetProperty("padding_value").GetSingle() != 0)
        {
            throw new InvalidDataException("Unsupported Gemma 4 Unified media processor.");
        }
    }

    internal static DenseProfile Read(JsonElement config, ImmutableArray<int> stops)
    {
        static void Check(bool valid)
        {
            if (!valid)
            {
                throw new InvalidDataException("Expected Gemma 4 12B Unified with standard local/global attention and media projections.");
            }
        }

        var c = config.GetProperty("text_config");
        var rope = c.GetProperty("rope_parameters");
        var full = rope.GetProperty("full_attention");
        var local = rope.GetProperty("sliding_attention");
        var vision = config.GetProperty("vision_config");
        var audio = config.GetProperty("audio_config");
        int N(string key) => c.GetProperty(key).GetInt32();
        bool B(string key) => c.GetProperty(key).GetBoolean();
        Check(config.GetProperty("architectures").EnumerateArray().Select(x => x.GetString())
            .SequenceEqual(["Gemma4UnifiedForConditionalGeneration"]) &&
            c.GetProperty("model_type").GetString() == "gemma4_unified_text" &&
            c.GetProperty("hidden_activation").GetString() == "gelu_pytorch_tanh" &&
            c.GetProperty("use_bidirectional_attention").GetString() == "vision" &&
            N("num_hidden_layers") == 48 && N("vocab_size") == 262144 && N("max_position_embeddings") == 262144 &&
            N("hidden_size") == 3840 && N("intermediate_size") == 15360 && N("hidden_size_per_layer_input") == 0 &&
            N("num_attention_heads") == 16 && N("num_key_value_heads") == 8 && N("num_global_key_value_heads") == 1 &&
            N("head_dim") == 256 && N("global_head_dim") == 512 && N("sliding_window") == Gemma4Unified.Window &&
            N("num_kv_shared_layers") == 0 && B("attention_k_eq_v") && B("tie_word_embeddings") &&
            !B("enable_moe_block") && !B("attention_bias") && !B("use_double_wide_mlp") &&
            c.GetProperty("rms_norm_eps").GetSingle() == 1e-6f && c.GetProperty("final_logit_softcapping").GetSingle() == 30 &&
            full.GetProperty("rope_type").GetString() == "proportional" && full.GetProperty("partial_rotary_factor").GetDouble() == 0.25 &&
            full.GetProperty("rope_theta").GetDouble() == 1000000 && local.GetProperty("rope_type").GetString() == "default" &&
            local.GetProperty("rope_theta").GetDouble() == 10000 &&
            c.GetProperty("layer_types").EnumerateArray().Select(x => x.GetString()).SequenceEqual(
                Enumerable.Range(0, 48).Select(i => Gemma4Unified.Global(i) ? "full_attention" : "sliding_attention")));
        Check(vision.GetProperty("model_patch_size").GetInt32() == 48 && vision.GetProperty("mm_embed_dim").GetInt32() == 3840 &&
            vision.GetProperty("mm_posemb_size").GetInt32() == 1120 && audio.GetProperty("audio_embed_dim").GetInt32() == 640 &&
            config.GetProperty("image_token_id").GetInt32() == 258880 && config.GetProperty("audio_token_id").GetInt32() == 258881 &&
            config.GetProperty("video_token_id").GetInt32() == 258884);

        bool packed = config.TryGetProperty("quantization_config", out var q);
        if (packed)
        {
            var groups = q.GetProperty("config_groups");
            var group = groups.GetProperty("group_0");
            var w = group.GetProperty("weights");
            Check(groups.EnumerateObject().Count() == 1 && q.GetProperty("quant_method").GetString() == "compressed-tensors" &&
                q.GetProperty("format").GetString() == "pack-quantized" && group.GetProperty("input_activations").ValueKind == JsonValueKind.Null &&
                group.GetProperty("output_activations").ValueKind == JsonValueKind.Null && w.GetProperty("type").GetString() == "int" &&
                w.GetProperty("strategy").GetString() == "group" && w.GetProperty("symmetric").GetBoolean() &&
                !w.GetProperty("dynamic").GetBoolean() && w.GetProperty("actorder").ValueKind == JsonValueKind.Null &&
                w.GetProperty("num_bits").GetInt32() == 4 && w.GetProperty("group_size").GetInt32() == 32);
        }

        return Gemma4Unified.Profile(packed, stops);
    }
}
