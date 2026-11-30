import torch
from transformers import LlamaConfig, LlamaModel

from chess_league_bot_nlu.export import Answers, Tags, Trunk, empty_cache
from chess_league_bot_nlu.heads.model import Reader


def tiny_reader() -> Reader:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    trunk = LlamaModel(config)
    trunk.set_attn_implementation("eager")
    return Reader(trunk).eval()


def whole(reader: Reader, ids: list[int]) -> torch.Tensor:
    return reader.states(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long))[0]


@torch.inference_mode()
def test_reading_a_message_at_a_time_through_the_cache_matches_reading_the_whole_thread():
    reader = tiny_reader()
    trunk = Trunk(reader)
    messages = [[3, 4, 5, 6], [7, 8], [9, 10, 11]]
    cache, read, total = empty_cache(reader, 1), [], 0
    for ids in messages:
        mask = torch.ones(1, total + len(ids), dtype=torch.long)
        positions = torch.arange(total, total + len(ids))[None]
        states, *cache = trunk(torch.tensor([ids]), mask, positions, *cache)
        read.append(states[0])
        total += len(ids)
    expected = whole(reader, [token for ids in messages for token in ids])
    assert torch.allclose(torch.cat(read), expected, atol=1e-5)


@torch.inference_mode()
def test_padding_at_the_end_of_a_batch_changes_no_real_token():
    reader = tiny_reader()
    longer, shorter = [3, 4, 5, 6, 7], [8, 9]
    ids = torch.tensor([longer, [*shorter, 0, 0, 0]])
    mask = torch.tensor([[1] * 5, [1, 1, 0, 0, 0]])
    states, *_ = Trunk(reader)(ids, mask, torch.arange(5).repeat(2, 1), *empty_cache(reader, 2))
    assert torch.allclose(states[0], whole(reader, longer), atol=1e-5)
    assert torch.allclose(states[1, :2], whole(reader, shorter), atol=1e-5)


@torch.inference_mode()
def test_the_heads_answer_as_the_reader_does():
    reader = tiny_reader()
    states = whole(reader, [3, 4, 5, 6, 7, 8])
    ahead = torch.tensor([4, 5, 5, 5, 5, 5])
    spans = torch.tensor([[1, 2], [4, 4]])
    questions = torch.tensor([[2, 0, 1, 1], [5, 0, 0, 0], [5, 1, 1, 1]])
    intents, events, arguments, time_tags = Tags(reader)(states, ahead)
    answers = Answers(reader)(states, spans, questions)
    times = torch.cat([torch.zeros(2, 1, dtype=torch.long), spans], -1)
    assert torch.allclose(intents, reader.intents(states))
    assert torch.allclose(events, reader.command_events(states))
    assert torch.allclose(arguments, reader.tag_scores(reader.arguments, states[None], ahead[None])[0])
    assert torch.allclose(time_tags, reader.tag_scores(reader.time_tags, states[None], ahead[None])[0])
    assert torch.allclose(answers, reader.answer_scores(states, reader.span_states(states[None], times), questions))
