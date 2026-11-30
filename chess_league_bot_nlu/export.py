"""A trained reader as ONNX, for arboters, which runs it with ONNX Runtime.

    uv run --group train --group export python -m chess_league_bot_nlu.export runs/smol/best runs/smol/onnx

Three graphs, one per stage of reading; a thread's answers ask about the times its tags found, which
the caller decodes from the tags in between:

- `model.onnx`, the trunk and the learned mix of its layers. In: `input_ids` and `position_ids`
  (batch, sequence), `attention_mask` (batch, cached + sequence; 1 for a token, 0 for padding), and
  each layer's cached keys and values, `past_key_values.{i}.key` and `.value` (batch, key-value heads,
  cached, head size), empty for a first read. Out: `states` (batch, sequence, hidden), the states the
  heads read, and `present.{i}.key` and `.value`, the cache with the new tokens appended. A token sees
  every unpadded token before it, cached or new, and itself.
- `tags.onnx`, the heads that read each token, on one sequence's states. In: `states` (tokens,
  hidden) and `ahead` (tokens), each token's look-ahead. Out: `intents`, `command_events`,
  `argument_tags` and `time_tags`, for every token.
- `answers.onnx`, the head that reads what each message does with each time. In: `states`, `spans`
  (times, 2), each tagged time's first and last token, and `questions` (questions, 4): a message's
  last token, a time, and whether the time is in that message and by its sender. Out: `answers`, for
  every question.

All are checked against the PyTorch reader before they are kept: a command, a thread read a message
at a time through the cache, and two commands padded into one batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from .heads.inputs import COMMAND_PREFIX, line
from .heads.model import Reader, load

OPSET = 18
TOLERANCE = 1e-4


class Trunk(nn.Module):
    """The trunk with its cache as plain inputs and outputs, and the mix of its layers."""

    def __init__(self, reader: Reader):
        super().__init__()
        self.trunk, self.mix, self.norm = reader.trunk, reader.mix, reader.norm

    def forward(self, input_ids, attention_mask, position_ids, *past):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

        batch, length = input_ids.shape
        x = self.trunk.embed_tokens(input_ids)
        cos, sin = self.trunk.rotary_emb(x, position_ids)
        cached = past[0].shape[2]
        keys = torch.arange(attention_mask.shape[1], device=x.device)
        queries = torch.arange(length, device=x.device) + cached
        visible = (keys[None, :] <= queries[:, None])[None, None] & attention_mask[:, None, None, :].bool()
        bias = torch.where(visible, 0.0, torch.finfo(x.dtype).min).to(x.dtype)
        hidden, present = [x], []
        for index, layer in enumerate(self.trunk.layers):
            attention = layer.self_attn
            h = layer.input_layernorm(x)
            shape = (batch, length, -1, attention.head_dim)
            q = attention.q_proj(h).view(shape).transpose(1, 2)
            k = attention.k_proj(h).view(shape).transpose(1, 2)
            v = attention.v_proj(h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat([past[2 * index], k], 2)
            v = torch.cat([past[2 * index + 1], v], 2)
            present += [k, v]
            groups = attention.num_key_value_groups
            scores = q @ repeat_kv(k, groups).transpose(2, 3) * attention.scaling + bias
            weights = torch.softmax(scores, -1, dtype=torch.float32).to(q.dtype)
            attended = (weights @ repeat_kv(v, groups)).transpose(1, 2).reshape(batch, length, -1)
            x = x + attention.o_proj(attended)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            hidden.append(x)
        hidden[-1] = self.trunk.norm(x)
        mixed = torch.einsum("l,lbth->bth", torch.softmax(self.mix, 0).to(x.dtype), torch.stack(hidden))
        return (self.norm(mixed), *present)


class Tags(nn.Module):
    """The heads that read each token, on one sequence's states."""

    def __init__(self, reader: Reader):
        super().__init__()
        self.reader = reader

    def forward(self, states, ahead):
        reader = self.reader
        pairs = torch.cat([states, states[ahead]], -1)
        return reader.intents(states), reader.command_events(states), reader.arguments(pairs), reader.time_tags(pairs)


class Answers(nn.Module):
    """What each message does with each time, on one thread's states."""

    def __init__(self, reader: Reader):
        super().__init__()
        self.reader = reader

    def forward(self, states, spans, questions):
        reader = self.reader
        keys = reader.span(torch.cat([states[spans[:, 0]], states[spans[:, 1]]], -1))
        return reader.answer_scores(states, keys, questions)


def cache_names(layers: int, prefix: str) -> list[str]:
    return [f"{prefix}.{index}.{part}" for index in range(layers) for part in ("key", "value")]


def empty_cache(reader: Reader, batch: int, length: int = 0) -> list[torch.Tensor]:
    config = reader.trunk.config
    shape = (batch, config.num_key_value_heads, length, config.hidden_size // config.num_attention_heads)
    return [torch.zeros(shape) for _ in range(2 * config.num_hidden_layers)]


def export(where: Path, out: Path) -> None:
    reader, tokenizer = load(where, "cpu")
    reader.trunk.set_attn_implementation("eager")
    out.mkdir(parents=True, exist_ok=True)
    layers = reader.trunk.config.num_hidden_layers
    past, present = cache_names(layers, "past_key_values"), cache_names(layers, "present")
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    example = (ids, torch.ones(1, 8, dtype=torch.long), torch.arange(3, 8)[None], *empty_cache(reader, 1, 3))
    with torch.inference_mode():
        batch, sequence, total = (torch.export.Dim(name, min=1) for name in ("batch", "sequence", "total"))
        cached = torch.export.Dim("cached", min=0)
        torch.onnx.export(
            Trunk(reader).eval(),
            example,
            str(out / "model.onnx"),
            input_names=["input_ids", "attention_mask", "position_ids", *past],
            output_names=["states", *present],
            dynamic_shapes=(
                {0: batch, 1: sequence},
                {0: batch, 1: total},
                {0: batch, 1: sequence},
                tuple({0: batch, 2: cached} for _ in past),
            ),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )
        hidden = reader.trunk.config.hidden_size
        states = torch.randn(6, hidden)
        tokens, times, questions = (torch.export.Dim(name, min=1) for name in ("tokens", "times", "questions"))
        torch.onnx.export(
            Tags(reader).eval(),
            (states, torch.tensor([2, 3, 4, 5, 5, 5])),
            str(out / "tags.onnx"),
            input_names=["states", "ahead"],
            output_names=["intents", "command_events", "argument_tags", "time_tags"],
            dynamic_shapes=({0: tokens}, {0: tokens}),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )
        torch.onnx.export(
            Answers(reader).eval(),
            (states, torch.tensor([[0, 1], [3, 4]]), torch.tensor([[2, 0, 1, 1], [5, 0, 0, 0], [5, 1, 1, 0]])),
            str(out / "answers.onnx"),
            input_names=["states", "spans", "questions"],
            output_names=["answers"],
            dynamic_shapes=({0: tokens}, {0: times}, {0: questions}),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )
    check(reader, tokenizer, out)


def check(reader: Reader, tokenizer, out: Path) -> None:
    """Fail unless ONNX Runtime reads what the PyTorch reader does."""
    import onnxruntime

    trunk = onnxruntime.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    tags = onnxruntime.InferenceSession(str(out / "tags.onnx"), providers=["CPUExecutionProvider"])
    answers = onnxruntime.InferenceSession(str(out / "answers.onnx"), providers=["CPUExecutionProvider"])
    layers = reader.trunk.config.num_hidden_layers
    past_names = cache_names(layers, "past_key_values")

    def run(ids: list[list[int]], mask: list[list[int]], positions: list[list[int]], cache: list) -> list:
        feed = {
            "input_ids": torch.tensor(ids).numpy(),
            "attention_mask": torch.tensor(mask).numpy(),
            "position_ids": torch.tensor(positions).numpy(),
            **{name: torch.as_tensor(value).numpy() for name, value in zip(past_names, cache, strict=True)},
        }
        return trunk.run(None, feed)

    def expected(ids: list[int]) -> torch.Tensor:
        with torch.inference_mode():
            return reader.states(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long))[0]

    def difference(name: str, found, wanted: torch.Tensor) -> None:
        gap = float((torch.as_tensor(found) - wanted).abs().max())
        print(f"  {name}: largest difference {gap:.1e}")
        if gap > TOLERANCE:
            raise SystemExit(f"{name} differs from the PyTorch reader by {gap:.1e}")

    command = line(tokenizer, COMMAND_PREFIX, "ping me when knight42's game starts").ids
    states, *_ = run([command], [[1] * len(command)], [list(range(len(command)))], empty_cache(reader, 1))
    difference("command states", states[0], expected(command))

    messages = [
        ("white", "can we do thu 19:00 or sat 14:00?"),
        ("black", "sat works"),
        ("white", "great, see you then"),
    ]
    lines = [line(tokenizer, f"{speaker}: ", text).ids for speaker, text in messages]
    cache, read, total = empty_cache(reader, 1), [], 0
    for ids in lines:
        states, *cache = run([ids], [[1] * (total + len(ids))], [list(range(total, total + len(ids)))], cache)
        read.append(torch.as_tensor(states[0]))
        total += len(ids)
    whole = [token for ids in lines for token in ids]
    wanted = expected(whole)
    difference("thread states, a message at a time", torch.cat(read), wanted)

    def tag_differences(what: str, states: torch.Tensor) -> None:
        ahead = torch.tensor([min(token + 4, len(states) - 1) for token in range(len(states))])
        found = tags.run(None, {"states": states.numpy(), "ahead": ahead.numpy()})
        with torch.inference_mode():
            references = (
                reader.intents(states),
                reader.command_events(states),
                reader.tag_scores(reader.arguments, states[None], ahead[None])[0],
                reader.tag_scores(reader.time_tags, states[None], ahead[None])[0],
            )
        for name, value, reference in zip(
            ("intents", "command_events", "argument_tags", "time_tags"), found, references, strict=True
        ):
            difference(f"{what} {name}", value, reference)

    tag_differences("thread", wanted)
    tag_differences("command", expected(command))
    ends = [len(lines[0]) - 1, len(lines[0]) + len(lines[1]) - 1]
    spans = torch.tensor([[3, 5], [8, 10]])
    questions = torch.tensor([[ends[0], 0, 1, 1], [ends[0], 1, 1, 1], [ends[1], 1, 0, 0]])
    (found,) = answers.run(None, {"states": wanted.numpy(), "spans": spans.numpy(), "questions": questions.numpy()})
    with torch.inference_mode():
        times = torch.cat([torch.zeros(len(spans), 1, dtype=torch.long), spans], -1)
        difference(
            "thread answers", found, reader.answer_scores(wanted, reader.span_states(wanted[None], times), questions)
        )

    short = line(tokenizer, COMMAND_PREFIX, "standings").ids
    width = len(command)
    padded = [command, short + [0] * (width - len(short))]
    mask = [[1] * width, [1] * len(short) + [0] * (width - len(short))]
    states, *_ = run(padded, mask, [list(range(width))] * 2, empty_cache(reader, 2))
    difference("padded batch, longer command", states[0], expected(command))
    difference("padded batch, shorter command", states[1][: len(short)], expected(short))


def main():
    export(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
