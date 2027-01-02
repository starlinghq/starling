"""Offline developer check against the source and an independent FP32 reconstruction."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

TOOL = (
    Path(__file__).resolve().parents[2]
    / "ai-dotnet/tools/Starlings.Ht4/bin/Release/net10.0/Starlings.Ht4.dll"
)


def codebook():
    state = np.arange(65536, dtype=np.int32)
    a = (state * 0x8D27) & 65535
    b = (state * 0xB27B) & 65535
    sums = 1024 + (a & 255) + (a >> 8) + (b & 255) + (b >> 8)
    return torch.tensor(
        (sums * 0.00676727294921875 - 10.3828125).astype(np.float16)
    ).float()


def unpack(words, n, k, left, right, book, transform):
    # Decode the circular states directly. File order is band / column tile /
    # row tile / half-row / row in tile / column in half-row.
    digits = (
        ((words[:, None] >> np.arange(28, -1, -4, dtype=np.uint32)) & 15)
        .reshape(-1, 256)
        .astype(np.uint16)
    )
    states = digits.copy()
    for i in range(1, 4):
        states |= np.roll(digits, i, axis=1) << (4 * i)
    w = book[torch.from_numpy(states.astype(np.int32))]
    w = (
        w.reshape(n // 128, k // 16, 8, 2, 16, 8)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n, k)
    )
    w = (w.view(-1, 128) @ transform).view(n, k).T.contiguous()
    w = (w.view(-1, 128) @ transform).view(k, n).T.contiguous()
    return right[:, None] * w * left[None, :]


def reconstruct(model, bundle):
    book = codebook()
    transform = torch.tensor([[1.0]])
    for _ in range(7):
        transform = torch.kron(transform, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    transform /= 128**0.5
    with (bundle / "model.hgn").open("rb") as f:
        count = struct.unpack_from("<Q", f.read(104), 8)[0]
        index = {}
        for _ in range(count):
            name, dtype, _, n, k, _, _, offset, size, _, _ = struct.unpack(
                "<96sII6QII", f.read(160)
            )
            index[name.rstrip(b"\0").decode()] = dtype, n, k, offset, size

        def read(name):
            dtype, n, k, offset, size = index[name]
            f.seek(offset)
            if dtype == 2:
                return torch.from_numpy(
                    np.fromfile(f, dtype="<f2", count=size // 2)
                ).float()
            return unpack(
                np.fromfile(f, dtype="<u4", count=size // 4),
                n,
                k,
                read(name[:-7] + ".suh"),
                read(name[:-7] + ".svh"),
                book,
                transform,
            )

        for name, parameter in model.named_parameters():
            tensor = read(name)
            if tensor.ndim == 2:
                tensor = tensor[: parameter.shape[0], : parameter.shape[1]]
            parameter.copy_(tensor.reshape_as(parameter))


def scores(model, sequences):
    return torch.stack(
        [
            model(torch.tensor([ids]), logits_to_keep=1).logits[0, -1].float()
            for ids in sequences
        ]
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("device", choices=("cuda", "rocm"))
    parser.add_argument("prompts", type=Path, help="JSON array of nonempty raw strings")
    parser.add_argument(
        "--min-agreement",
        type=float,
        help="Optional minimum fraction matching the source top token",
    )
    parser.add_argument(
        "--max-error",
        type=float,
        default=0.005,
        help="Max logit difference vs decoded FP32 reference",
    )
    args = parser.parse_args()
    tool = ["dotnet", TOOL]
    subprocess.run([*tool, "verify", args.bundle], check=True)
    metadata = json.loads((args.bundle / "ht4.json").read_bytes())
    for name, digest in metadata["Sources"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Expected local source file names")
        with (args.source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Different source file {name}")
    texts = json.loads(args.prompts.read_bytes())
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(s, str) and s for s in texts)
    ):
        raise ValueError("Supply at least one nonempty prompt")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    ids = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
    actual = json.loads(
        subprocess.check_output([*tool, "encode", args.bundle, args.prompts])
    )
    if actual != ids:
        raise ValueError("Tokenizer differs from the original on this corpus")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        inputs = path / "ids.json"
        inputs.write_text(json.dumps(ids))
        out = path / "logits.f32"
        subprocess.run(
            [*tool, "logits", args.device, args.bundle, inputs, out], check=True
        )
        device = torch.from_numpy(np.fromfile(out, dtype="<f4")).reshape(
            len(ids), metadata["Profile"]["Vocabulary"]
        )

    model = AutoModelForCausalLM.from_pretrained(
        str(args.source.resolve()),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.float32,
    ).eval()
    source = scores(model, ids)
    reconstruct(model, args.bundle)
    decoded = scores(model, ids)
    error = (device - decoded).abs().max().item()
    parity = int((device.argmax(1) == decoded.argmax(1)).sum())
    original = int((device.argmax(1) == source.argmax(1)).sum())
    divergence = (
        source.softmax(1) * (source.log_softmax(1) - device.log_softmax(1))
    ).sum(1)
    report = {
        "cases": len(ids),
        "prompt_lengths": list(map(len, ids)),
        "original_top1_matches": original,
        "mean_kl_nats": divergence.mean().item(),
        "decoded_top1_matches": parity,
        "max_abs_logit_error": error,
    }
    print(json.dumps(report, allow_nan=False))
    if not error <= args.max_error or parity != len(ids):
        raise SystemExit("Device disagrees with the decoded-weight reference")
    if args.min_agreement is not None and not original / len(ids) >= args.min_agreement:
        raise SystemExit("Quantization failed the chosen source-agreement threshold")


if __name__ == "__main__":
    main()
