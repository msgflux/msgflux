import pytest

from msgflux.models.usage import UsageCodec


def test_usage_codec_normalizes_chat_completions():
    raw = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {
            "cached_tokens": 80,
            "cache_write_tokens": 10,
        },
        "completion_tokens_details": {"reasoning_tokens": 12},
        "cost": 0.01,
    }

    usage = UsageCodec().normalize(raw)

    assert usage.input_tokens == 100
    assert usage.output_tokens == 20
    assert usage.total_tokens == 120
    assert usage.cache_hit_percentage == 80.0
    assert usage.input_tokens_details.cached_tokens == 80
    assert usage.input_tokens_details.cache_write_tokens == 10
    assert usage.output_tokens_details.reasoning_tokens == 12
    assert usage.cost == 0.01
    assert usage.raw == raw
    assert usage.raw is not raw


def test_usage_codec_normalizes_responses_and_calculates_total():
    usage = UsageCodec().normalize(
        {
            "input_tokens": 40,
            "output_tokens": 8,
            "input_tokens_details": {"cached_tokens": 32},
            "output_tokens_details": {"reasoning_tokens": 5},
        }
    )

    assert usage.input_tokens == 40
    assert usage.output_tokens == 8
    assert usage.total_tokens == 48
    assert usage.cache_hit_percentage == 80.0
    assert usage.input_tokens_details.cached_tokens == 32
    assert usage.output_tokens_details.reasoning_tokens == 5


def test_usage_codec_normalizes_anthropic_thinking_tokens():
    raw = {
        "input_tokens": 70,
        "output_tokens": 396,
        "output_tokens_details": {"thinking_tokens": 393},
    }
    usage = UsageCodec().normalize(raw)
    assert usage.output_tokens_details.reasoning_tokens == 393
    assert usage.output_tokens == 396
    assert usage.total_tokens == 466
    assert usage.raw == raw


def test_usage_codec_preserves_image_token_details():
    usage = UsageCodec().normalize(
        {
            "input_tokens": 12,
            "output_tokens": 20,
            "total_tokens": 32,
            "input_tokens_details": {"text_tokens": 4, "image_tokens": 8},
            "output_tokens_details": {"text_tokens": 0, "image_tokens": 20},
        }
    )

    assert usage.input_tokens_details.text_tokens == 4
    assert usage.input_tokens_details.image_tokens == 8
    assert usage.output_tokens_details.text_tokens == 0
    assert usage.output_tokens_details.image_tokens == 20


def test_usage_codec_normalizes_transcription_details_and_duration():
    token_usage = UsageCodec().normalize(
        {
            "input_tokens": 14,
            "input_token_details": {"audio_tokens": 12, "text_tokens": 2},
            "output_tokens": 3,
            "total_tokens": 17,
        }
    )
    duration_usage = UsageCodec().normalize({"type": "duration", "seconds": 9})

    assert token_usage.input_tokens_details.audio_tokens == 12
    assert token_usage.input_tokens_details.text_tokens == 2
    assert duration_usage.duration_seconds == 9


def test_usage_codec_normalizes_anthropic_and_google_aliases():
    anthropic = UsageCodec().normalize(
        {
            "input_tokens": 50,
            "output_tokens": 10,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 20,
        }
    )
    google = UsageCodec().normalize(
        {
            "prompt_token_count": 70,
            "candidates_token_count": 9,
            "total_token_count": 85,
            "cached_content_token_count": 60,
            "thoughts_token_count": 6,
        }
    )

    assert anthropic.input_tokens_details.cached_tokens == 30
    assert anthropic.cache_hit_percentage == 60.0
    assert anthropic.input_tokens_details.cache_write_tokens == 20
    assert google.input_tokens == 70
    assert google.output_tokens == 9
    assert google.total_tokens == 85
    assert google.input_tokens_details.cached_tokens == 60
    assert google.cache_hit_percentage == pytest.approx(85.7142857143)
    assert google.output_tokens_details.reasoning_tokens == 6


def test_usage_codec_keeps_missing_detail_counters_unknown():
    usage = UsageCodec().normalize({"input_tokens": 100, "output_tokens": 10})

    assert usage.input_tokens_details.cached_tokens is None
    assert usage.input_tokens_details.cache_write_tokens is None
    assert usage.input_tokens_details.audio_tokens is None
    assert usage.input_tokens_details.video_tokens is None
    assert usage.input_tokens_details.image_tokens is None
    assert usage.input_tokens_details.text_tokens is None
    assert usage.output_tokens_details.reasoning_tokens is None
    assert usage.output_tokens_details.audio_tokens is None
    assert usage.output_tokens_details.image_tokens is None
    assert usage.output_tokens_details.text_tokens is None
    assert usage.output_tokens_details.accepted_prediction_tokens is None
    assert usage.output_tokens_details.rejected_prediction_tokens is None
    assert usage.cache_hit_percentage is None


@pytest.mark.parametrize("cached", [0, 80])
def test_usage_codec_preserves_deepseek_native_cache_hits(cached):
    usage = UsageCodec().normalize(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prompt_cache_hit_tokens": cached,
        }
    )

    assert usage.input_tokens_details.cached_tokens == cached
    assert usage.cache_hit_percentage == cached


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"input_tokens": 100}, None),
        ({"output_tokens": 10}, None),
        ({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}}, 0.0),
        ({"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}, None),
        (
            {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 11}},
            None,
        ),
        (
            {"input_tokens": 10, "input_tokens_details": {"cached_tokens": -1}},
            None,
        ),
    ],
)
def test_usage_codec_calculates_valid_cache_hit_percentage(raw, expected):
    usage = UsageCodec().normalize(raw)

    assert usage.cache_hit_percentage == expected


@pytest.mark.parametrize("reported_total", [True, False])
@pytest.mark.parametrize(
    "cached,percentage", [(0, 0.0), (4, 66.66666666666666), (None, None)]
)
def test_gemini_interactions_usage_counts_thoughts_once(
    cached, percentage, reported_total
):
    raw = {
        "total_input_tokens": 6,
        "total_output_tokens": 1,
        "total_thought_tokens": 64,
        "total_tokens": 71,
    }
    if not reported_total:
        raw.pop("total_tokens")
    if cached is not None:
        raw["total_cached_tokens"] = cached
    codec = UsageCodec()
    usage = codec.normalize(raw)
    assert usage.input_tokens == 6
    assert usage.output_tokens == 65
    assert usage.total_tokens == 71
    assert usage.output_tokens_details.reasoning_tokens == 64
    assert usage.input_tokens_details.cached_tokens == cached
    assert usage.cache_hit_percentage == percentage
    assert usage.raw == raw
    assert codec.normalize(usage).output_tokens == 65
