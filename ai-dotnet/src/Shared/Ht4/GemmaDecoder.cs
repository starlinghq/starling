using System.Runtime.InteropServices;
using Starlings.Weights;

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

// The two layouts use the same decoder and KV cache. Only the linear projections differ.
internal sealed partial class GemmaDecoder
{
    private const int Hidden = 3840;
    private const int Mlp = 15360;
    private const int Vocabulary = 262144;
    private const int Heads = 16;
    private const int Splits = 8;
    private readonly DeviceSession _device;
    private readonly bool _fullPrecision;
    private readonly int _capacity;
    private readonly int _local, _cacheBytes;
    private readonly Layer[] _layers = new Layer[48];
    private readonly DeviceSpan _embedding, _tokens, _final, _localFreq, _globalFreq;
    private readonly DeviceSpan _state, _input, _q, _k, _v, _scores, _mixed;
    private readonly DeviceSpan _residual, _gate, _up, _rotated, _partial, _result;
    private readonly DeviceSpan _packedInput, _segments;
    private readonly nint _combine, _tiles, _packX, _segment, _finish;
    private readonly nint _embed, _norm, _heads, _attention, _geglu, _logits, _q4, _q4Batch;

    private readonly record struct Matrix(Ht4Matrix Ht4, DeviceSpan Weights, DeviceSpan Scale, int N, int K);

    private sealed record Layer(bool Global, DeviceSpan Before, DeviceSpan After, DeviceSpan BeforeMlp,
        DeviceSpan AfterMlp, DeviceSpan Scalar, DeviceSpan Keys, DeviceSpan Values, DeviceSpan QueryNorm,
        DeviceSpan KeyNorm, Matrix Query, Matrix Key, Matrix Value, Matrix Output, Matrix Gate, Matrix Up, Matrix Down);

    [StructLayout(LayoutKind.Sequential)]
    private struct Step
    {
        internal nint A, B, C, D, E, F, Sequences;
        internal int Width, Outputs, Rows, Position, Capacity, Dim, Kv, Image, Compact;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct HeadGroup
    {
        internal Step Query;
        internal nint Key, Value, KeyNorm, Keys, Values;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProjectionGroup
    {
        internal Step First;
        internal nint Second, Scale2, Out2, Third, Scale3, Out3;
        internal int Width2;
    }

#if STARLINGS_CUDA
    private readonly uint _outputBlocks;
    private readonly nint _gatePrompt, _gateShort, _downPrompt, _qkvPrompt, _outputPrompt;
#endif
    private readonly nint _argmax, _group, _gather, _normDecode;
    private readonly DeviceSpan _winners, _maxima, _ids, _sequences;
    private readonly nint _batchLogits, _q4Four, _quick;
    internal int Selected { get; set; }
    private int _lastRows;

    internal int Chunk { get; }

    internal GemmaDecoder(DeviceSession device, HgnFile file, DenseProfile profile, int capacity, bool fullPrecision, int slots)
    {
        _device = device;
        _fullPrecision = fullPrecision;
        bool group32 = profile.Family == Gemma4Unified.Group32;
        Chunk = Math.Min(capacity, group32 ? 512 : 280);
        _cacheBytes = group32 && !fullPrecision ? sizeof(ushort) : sizeof(float);
        _capacity = capacity;
        // Reserve the entire incoming chunk in addition to the prior sliding
        // window. No cache row needed by an early query can be overwritten.
        _local = Math.Min(capacity, Gemma4Unified.Window + Chunk - 1);
        _argmax = device.Lookup("gemma_argmax");
        _group = device.Lookup("gemma_q4_group");
        _quick = device.Lookup("gemma_q4_decode");
        _batchLogits = device.Lookup("gemma_batch_logits");
        _q4Four = device.Lookup("gemma_q4_four");
        _winners = device.Allocate((ulong)slots * 256, DType.I32);
        _ids = device.Allocate((ulong)slots, DType.I32);
        _sequences = device.Allocate((ulong)(Chunk * 2 + slots), DType.I32);
        _gather = device.Lookup("gemma_gather");
        _maxima = Float(256 * slots);
        _embed = device.Lookup("gemma_embed");
        _norm = device.Lookup("gemma_norm");
        _normDecode = device.Lookup("gemma_norm_decode");
        _heads = device.Lookup("gemma_heads");
        _attention = device.Lookup("gemma_attention");
        _segment = device.Lookup("gemma_segment_attention");
        _finish = device.Lookup("gemma_finish_attention");
        _segments = Float(slots * Heads * Math.Max(4, (capacity + 127) / 128) * 514);
        _geglu = device.Lookup("gemma_geglu");
        _logits = device.Lookup("gemma_logits");
        _q4 = device.Lookup("gemma_q4");
        _q4Batch = device.Lookup("gemma_q4_batch");
        _combine = device.Lookup("gemma_q4_finish");
        _tiles = device.Lookup("gemma_q4_tiles");
        _packX = device.Lookup("gemma_pack_x");
#if STARLINGS_CUDA
        int capability = DeviceNative.ComputeCapability();
        _window = capability == 89 ? device.Lookup("gemma_prompt_window") : 0;
        _gatePrompt = device.Lookup("gemma_gate_prompt");
        _gateShort = device.Lookup("gemma_gate_short");
        _downPrompt = device.Lookup("gemma_down_prompt");
        _qkvPrompt = device.Lookup("gemma_qkv_prompt");
        // The 128-column tile spreads short output grids across more
        // multiprocessors on SM86. Keep the 192-column tile on SM89.
        _outputBlocks = capability == 86 ? Hidden / 128u : Hidden / 192u;
        _outputPrompt = capability == 86 ? _qkvPrompt : device.Lookup("gemma_output_prompt");
#endif
        var pack = device.Lookup("gemma_pack");
        _packedInput = group32 ? device.Allocate((ulong)(RoundTile(Chunk) * Mlp), DType.F16) : default;
        var source = group32 ? device.Allocate(Hidden * Mlp / 2, DType.U8) : default;
        var scales = group32 ? device.Allocate(Hidden * Mlp / 16, DType.U8) : default;

        _embedding = Load("model.embed_tokens.weight");
        if (group32 && !_fullPrecision)
        {
            var table = device.Allocate(Vocabulary * Hidden, DType.U8);
            Span<int> mismatch = stackalloc int[1] { 0 };
            device.Upload<int>(_ids, mismatch);
            device.Enqueue(device.Lookup("gemma_table"), Vocabulary * (Hidden / 256), 1,
                new Step { A = _embedding.Address, B = table.Address, C = _ids.Address });
            device.Download<int>(_ids, mismatch);
            if (mismatch[0] == 0)
            {
                device.Retire(_embedding);
                _embedding = table;
                _embed = device.Lookup("gemma_table_embed");
                _logits = device.Lookup("gemma_palette_single");
                _batchLogits = device.Lookup("gemma_palette_batch");
            }
            else
            {
                device.Retire(table);
            }
        }
        _final = Load("model.norm.weight");
        _mediaNorm = device.Lookup("gemma_media_norm");
        _mediaLinear = device.Lookup("gemma_media_linear");
        const string Vision = "model.vision_embedder.";
        Norm MediaNorm(string name) => new(Load(Vision + name + ".weight"), Load(Vision + name + ".bias"));
        _ln1 = MediaNorm("patch_ln1");
        _ln2 = MediaNorm("patch_ln2");
        _posNorm = MediaNorm("pos_norm");
        _coordinates = Load(Vision + "pos_embedding");
        _patch = Load(Vision + "patch_dense.weight");
        _patchBias = Load(Vision + "patch_dense.bias");
        _vision = Load("model.embed_vision.embedding_projection.weight");
        _audio = Load("model.embed_audio.embedding_projection.weight");
        _localFreq = Frequencies(256, 128, 10000);
        _globalFreq = Frequencies(512, 64, 1000000);
        _tokens = device.Allocate((ulong)Chunk, DType.I32);
        _state = Float(Chunk * Hidden);
        _input = Float(Chunk * Hidden);
        _q = Float(Chunk * 8192);
        _k = Float(Chunk * 2048);
        _v = Float(Chunk * 2048);
        _scores = Float((long)RoundTile(Chunk) * Heads * RoundTile(capacity));
        if (group32 && !_fullPrecision)
        {
            _cache = device.Lookup("gemma_prompt_cache");
            _queries = device.Lookup("gemma_prompt_queries");
            _products = device.Lookup("gemma_prompt_scores");
            _softmax = device.Lookup("gemma_prompt_softmax");
            _values = device.Lookup("gemma_prompt_values");
            int visible = Math.Min(TileContext, RoundTile(capacity));
            ulong items = (ulong)Math.Max(visible * 512, RoundTile(_local) * 2048);
            _promptKeys = device.Allocate(items, DType.F16);
            _promptValues = device.Allocate(items, DType.F16);
            _probabilities = device.Allocate((ulong)RoundTile(Chunk) * Heads * (uint)visible, DType.F16);
        }
        _mixed = Float(Chunk * 8192);
        _residual = Float(Chunk * Hidden);
        _gate = Float(Chunk * Mlp);
        _up = Float(Chunk * Mlp);
        _rotated = group32 ? default : Float(Chunk * Mlp);
        _partial = group32 ? Float(8 << 20) : Float(Chunk * Mlp * Splits);
        _result = Float(slots * Vocabulary);
        for (int i = 0; i < _layers.Length; i++)
        {
            string root = FormattableString.Invariant($"model.layers.{i}.");
            bool global = Gemma4Unified.Global(i);
            long length = global ? 512L * capacity : 2048L * _local;
            Matrix MatrixFor(string suffix)
            {
                string name = root + suffix + "_proj";
                if (!group32)
                {
                    return new(device.LoadHt4(file, name), default, default, 0, 0);
                }

                string tensor = name + ".weight";
                var shape = file[tensor].Shape;
                int groups = shape[0] * shape[1] / 32;
                var weights = device.Allocate((ulong)groups * 16, DType.U8);
                var scale = device.Allocate((ulong)groups * 2, DType.U8);
                device.Upload<byte>(source, file.Read(tensor));
                device.Upload<byte>(scales, file.Read(tensor + "_scale"));
                device.Enqueue(pack, (uint)groups / 256, 1, new Step
                {
                    A = source.Address,
                    B = weights.Address,
                    C = scales.Address,
                    D = scale.Address,
                    Width = shape[1],
                });
                return new(default, weights, scale, shape[0], shape[1]);
            }

            DeviceSpan Cache() => device.Allocate((ulong)(length * slots),
                _cacheBytes == sizeof(ushort) ? DType.F16 : DType.F32);
            _layers[i] = new(global, Load(root + "input_layernorm.weight"), Load(root + "post_attention_layernorm.weight"),
                Load(root + "pre_feedforward_layernorm.weight"), Load(root + "post_feedforward_layernorm.weight"),
                Load(root + "layer_scalar"), Cache(), Cache(),
                Load(root + "self_attn.q_norm.weight"), Load(root + "self_attn.k_norm.weight"),
                MatrixFor("self_attn.q"), MatrixFor("self_attn.k"), global ? default : MatrixFor("self_attn.v"),
                MatrixFor("self_attn.o"), MatrixFor("mlp.gate"), MatrixFor("mlp.up"), MatrixFor("mlp.down"));
        }

        if (group32)
        {
            device.Retire(source);
            device.Retire(scales);
        }

        DeviceSpan Float(long size) => device.Allocate((ulong)size, DType.F32);
        DeviceSpan Load(string name)
        {
            byte[] data = file.Read(name);
            var buffer = device.Allocate((ulong)data.Length, DType.U8);
            device.Upload<byte>(buffer, data);
            return buffer;
        }

        DeviceSpan Frequencies(int dim, int angles, int theta)
        {
            var freq = new float[dim / 2];
            for (int i = 0; i < angles; i++)
            {
                freq[i] = (float)Math.Pow(theta, -2.0 * i / dim);
            }

            var buffer = Float(freq.Length);
            device.Upload<float>(buffer, freq);
            return buffer;
        }
    }

    private void Project(in Matrix matrix, DeviceSpan input, DeviceSpan output, int rows, bool decode, bool packed = false)
    {
        if (matrix.Weights.Address == 0)
        {
            _device.Project(matrix.Ht4, input, output, _rotated, _partial, Splits, rows: rows);
            return;
        }

        var step = new Step
        {
            A = input.Address,
            B = matrix.Weights.Address,
            C = matrix.Scale.Address,
            D = output.Address,
            E = _packedInput.Address,
            Width = matrix.K,
            Outputs = matrix.N,
            Rows = rows,
        };
        if (!_fullPrecision && rows <= 4)
        {
            _device.Enqueue(_quick, (uint)matrix.N / 16, 1, step);
            return;
        }

        if (decode && rows > 2)
        {
            _device.Enqueue(_q4Four, (uint)matrix.N / 16, 1, step);
            return;
        }

        if (rows <= 2 || _fullPrecision)
        {
            _device.Enqueue(rows == 1 ? _q4 : _q4Batch, (uint)matrix.N / 16, (uint)(rows + 1) / 2, step);
            return;
        }

#if STARLINGS_CUDA
        if (!packed)
        {
            _device.Enqueue(_packX, (uint)matrix.K / 128, (uint)RoundTile(rows) / 16, step);
        }
        if (rows >= 192 && matrix.N >= 2048)
        {
            if (matrix.N == Hidden)
            {
                _device.Enqueue(_outputPrompt, _outputBlocks, (uint)RoundTile(rows) / 64, step, block: 128);
            }
            else
            {
                _device.Enqueue(_qkvPrompt, (uint)matrix.N / 128, (uint)RoundTile(rows) / 64, step, block: 128);
            }

            return;
        }

        int height = rows > 128 ? 64 : 32;
        const int TargetBlocks = 768;
#else
        uint groups = (uint)((rows + 15) / 16 * 16 * (matrix.K / 32));
        if (!packed)
        {
            _device.Enqueue(_packX, (groups + 255) / 256, 1, step);
        }
        const int height = 32;
        const int TargetBlocks = 256;
#endif
#if STARLINGS_CUDA
        int width = rows > 128 && matrix.N % 192 == 0 ? 192 : 128;
#else
        const int width = 128;
#endif
        int x = matrix.N / width, y = (rows + height - 1) / height;
        int elements = rows * matrix.N;
        int limit = Math.Min(32, Math.Min(matrix.K / 256, (int)_partial.Length / elements));
        int slices = Math.Clamp(TargetBlocks / (x * y), 1, limit);
        step.Dim = slices;
        step.F = _partial.Address;
        _device.Enqueue(_tiles, (uint)x, (uint)y, step, (uint)slices, 128);
        if (slices > 1)
        {
            _device.Enqueue(_combine, (uint)(elements + 255) / 256, 1, step);
        }
    }

    private void ProjectGroup(int rows, Matrix first, DeviceSpan a, Matrix second, DeviceSpan b,
        Matrix third = default, DeviceSpan c = default)
    {
        if (_fullPrecision || rows > 4 || first.Weights.Address == 0)
        {
            Project(first, _input, a, rows, false);
            // Q/K/V and gate/up reuse the first projection's packed activations.
            Project(second, _input, b, rows, false, packed: true);
            if (c.Address != 0)
            {
                Project(third, _input, c, rows, false, packed: true);
            }

            return;
        }

        _device.Enqueue(_group, (uint)(first.N + second.N + third.N) / 16, 1, new ProjectionGroup
        {
            First = new Step
            {
                A = _input.Address,
                B = first.Weights.Address,
                C = first.Scale.Address,
                D = a.Address,
                Width = first.K,
                Outputs = first.N,
                Rows = rows,
            },
            Second = second.Weights.Address,
            Scale2 = second.Scale.Address,
            Out2 = b.Address,
            Third = third.Weights.Address,
            Scale3 = third.Scale.Address,
            Out3 = c.Address,
            Width2 = second.N,
        });
    }

    internal void DecodeGreedy(ReadOnlySpan<int> slots, ReadOnlySpan<int> positions, ReadOnlySpan<int> tokens, Span<int> results)
    {
        Span<int> info = stackalloc int[8];
        int max = 0;
        for (int i = 0; i < tokens.Length; i++)
        {
            info[2 * i] = positions[i];
            info[(2 * i) + 1] = slots[i];
            max = Math.Max(max, positions[i]);
        }

        _device.Upload<int>(_sequences, info[..(tokens.Length * 2)]);
        Forward(tokens, max, [], decode: true);
        _device.Enqueue(_batchLogits, Vocabulary / 8, 1, new Step
        {
            A = _input.Address,
            B = _embedding.Address,
            C = _result.Address,
            Rows = tokens.Length,
            Width = Hidden,
        });
        ReadGreedy(results);
    }

    internal void PrefillGreedy(ReadOnlySpan<int> slots, ReadOnlySpan<int> positions, ReadOnlySpan<int> lengths,
        ReadOnlySpan<int> tokens, Span<int> results)
    {
        int count = tokens.Length, row = 0;
        Span<int> info = stackalloc int[(count * 2) + slots.Length];
        for (int i = 0; i < slots.Length; i++)
        {
            for (int j = 0; j < lengths[i]; j++)
            {
                info[row * 2] = positions[i] + j;
                info[(row * 2) + 1] = slots[i];
                row++;
            }

            info[(count * 2) + i] = row - 1;
        }

        _device.Upload<int>(_sequences, info);
        Forward(tokens, 0, [], prefill: true);
        _device.Enqueue(_gather, Hidden / 256, (uint)slots.Length, new Step
        {
            A = _input.Address,
            D = _state.Address,
            Sequences = _sequences.Address + (count * 2 * sizeof(int)),
        });
        _device.Enqueue(_batchLogits, Vocabulary / 8, 1, new Step
        {
            A = _state.Address,
            B = _embedding.Address,
            C = _result.Address,
            Rows = slots.Length,
            Width = Hidden,
        });
        ReadGreedy(results);
    }

    internal void Forward(ReadOnlySpan<int> tokens, int position, Span<float> logits, bool decode = false, bool prefill = false)
    {
        Embed(tokens);
        Evaluate(tokens.Length, position, 0, logits, decode, prefill);
    }

    private void Embed(ReadOnlySpan<int> tokens)
    {
        int rows = tokens.Length;
        var step = new Step { Width = Hidden, Rows = rows };
        _device.Upload(_tokens, tokens);
        step.A = _embedding.Address;
        step.B = _tokens.Address;
        step.C = _state.Address;
        _device.Enqueue(_embed, Hidden / 256, (uint)rows, step);
    }

    private void Evaluate(int rows, int position, int image, Span<float> logits, bool decode = false, bool prefill = false)
    {
#if STARLINGS_CUDA
        int compact = _cacheBytes == sizeof(ushort) && rows <= 4 ? 1 : 0;
#else
        int compact = 0;
#endif
        var step = new Step
        {
            Width = _cacheBytes,
            Rows = rows,
            Position = position,
            Image = image,
            Sequences = decode || prefill ? _sequences.Address : 0,
            Compact = compact,
        };
        void Normalize(DeviceSpan before, DeviceSpan after = default, DeviceSpan scalar = default)
        {
            nint kernel = rows <= 4 && after.Address != 0 ? _normDecode : _norm;
            _device.Enqueue(kernel, (uint)rows, 1, new Step
            {
                A = _state.Address,
                B = before.Address,
                C = _input.Address,
                D = after.Address == 0 ? 0 : _residual.Address,
                E = after.Address,
                F = scalar.Address,
                Width = Hidden,
                Rows = rows,
                Compact = before.Address == _final.Address ? 0 : compact,
            });
        }

        Normalize(_layers[0].Before);
        for (int i = 0; i < _layers.Length; i++)
        {
            var layer = _layers[i];
            step.Dim = layer.Global ? 512 : 256;
            step.Kv = layer.Global ? 1 : 8;
            step.Capacity = layer.Global ? _capacity : _local;
            ProjectGroup(rows, layer.Query, _q, layer.Key, _k, layer.Value, layer.Global ? default : _v);

            nint offset = decode || prefill ? 0 : (nint)Selected * step.Capacity * step.Kv * step.Dim * _cacheBytes;
            step.A = _q.Address;
            step.B = layer.QueryNorm.Address;
            step.C = (layer.Global ? _globalFreq : _localFreq).Address;
            step.D = 0;
            _device.Enqueue(_heads, (uint)(Heads + 2 * step.Kv), (uint)rows, new HeadGroup
            {
                Query = step,
                Key = _k.Address,
                Value = (layer.Global ? _k : _v).Address,
                KeyNorm = layer.KeyNorm.Address,
                Keys = layer.Keys.Address + offset,
                Values = layer.Values.Address + offset,
            });
            step.A = _q.Address;
            step.B = layer.Keys.Address + offset;
            step.C = layer.Values.Address + offset;
            step.D = _mixed.Address;
            step.E = _scores.Address;
            bool packed = false;
            if (prefill)
            {
                // Rows in one packed tile can belong to unrelated conversations.
                // Each query reads only its own slot and causal history.
                _device.Enqueue(_attention, Heads, (uint)rows, step);
            }
            else
            {
                packed = Attend(step);
            }

            Project(layer.Output, _mixed, _residual, rows, decode, packed);
            Normalize(layer.BeforeMlp, layer.After);
#if STARLINGS_CUDA
            if (rows >= 192 && _cacheBytes == sizeof(ushort))
            {
                ProjectMlp(layer, (uint)rows);
            }
            else
#endif
            {
                ProjectGroup(rows, layer.Gate, _gate, layer.Up, _up);
                step.A = _gate.Address;
                step.B = _up.Address;
                step.C = _packedInput.Address;
                _device.Enqueue(_geglu, (uint)rows * (Mlp / 256), 1, step);
                Project(layer.Down, compact != 0 ? _packedInput : _gate, _residual, rows, decode);
            }

            Normalize(i + 1 == _layers.Length ? _final : _layers[i + 1].Before, layer.AfterMlp, layer.Scalar);
        }

        _lastRows = rows;
        if (!logits.IsEmpty)
        {
            ProjectLogits();
            _device.Download(_result, logits);
            foreach (float x in logits)
            {
                if (!float.IsFinite(x))
                {
                    throw new InvalidDataException("Non-finite Gemma logits.");
                }
            }
        }
    }

#if STARLINGS_CUDA
    // Pack with zero padding to a full tile. The float gate buffer
    // has room for twice as many packed rows. Write only actual rows
    // to the residual, which may have no slack at the context limit.
    private void ProjectMlp(Layer layer, uint rows)
    {
        uint padded = (uint)RoundTile((int)rows);
        bool narrow = padded % 128 != 0;
        uint tiles = padded / (narrow ? 64u : 128u);
        _device.Enqueue(_packX, Hidden / 128, padded / 16, new Step
        {
            A = _input.Address,
            E = _packedInput.Address,
            Width = Hidden,
            Rows = (int)rows,
        });
        _device.Enqueue(narrow ? _gateShort : _gatePrompt, narrow ? Mlp / 128u : Mlp / 64u, tiles, new Step
        {
            A = layer.Up.Weights.Address,
            B = layer.Gate.Weights.Address,
            C = layer.Gate.Scale.Address,
            D = _gate.Address,
            E = _packedInput.Address,
            F = layer.Up.Scale.Address,
            Width = Hidden,
            Outputs = Mlp,
        }, block: 128);
        _device.Enqueue(narrow ? _outputPrompt : _downPrompt, narrow ? _outputBlocks : Hidden / 96u, tiles, new Step
        {
            B = layer.Down.Weights.Address,
            C = layer.Down.Scale.Address,
            D = _residual.Address,
            E = _gate.Address,
            Width = Mlp,
            Outputs = Hidden,
            Rows = (int)rows,
        }, block: 128);
    }
#endif

    private void ProjectLogits() =>
        _device.Enqueue(_logits, Vocabulary / 8, 1, new Step
        {
            A = _input.Address,
            B = _embedding.Address,
            C = _result.Address,
            Rows = _lastRows,
            Width = Hidden,
        });

    internal int Greedy()
    {
        ProjectLogits();
        Span<int> token = stackalloc int[1];
        ReadGreedy(token);
        return token[0];
    }

    private void ReadGreedy(Span<int> tokens)
    {
        var step = new Step
        {
            A = _result.Address,
            B = _winners.Address,
            C = _maxima.Address,
            D = _ids.Address,
            Width = Vocabulary,
        };
        _device.Enqueue(_argmax, 256, (uint)tokens.Length, step);
        step.Width = 256;
        _device.Enqueue(_argmax, 1, (uint)tokens.Length, step);
        _device.Download(_ids, tokens);
        foreach (int token in tokens)
        {
            if ((uint)token >= Vocabulary)
            {
                throw new InvalidDataException("Non-finite Gemma logits.");
            }
        }
    }
}
