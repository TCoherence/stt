"""Pluggable transcription backends: faster-whisper or mlx-whisper."""
from typing import Iterator, NamedTuple, Optional, Tuple

from stslib import cfg


class Segment(NamedTuple):
    start: float
    end: float
    text: str


# mlx-community naming is inconsistent — some repos have `-mlx` suffix, some don't.
# Verified against https://huggingface.co/mlx-community.
# Top-level kwargs of mlx_whisper.transcribe() (0.4.x) that we forward when a
# caller passes them in `extra`. Anything outside this set — including
# faster-whisper-only kwargs like `vad_filter`, `beam_size`, `hotwords` — is
# dropped silently so callers can stay engine-agnostic without crashing mlx.
_MLX_FORWARDABLE_EXTRAS = frozenset({
    'temperature',
    'verbose',
    'compression_ratio_threshold',
    'logprob_threshold',
    'no_speech_threshold',
    'word_timestamps',
    'prepend_punctuations',
    'append_punctuations',
    'clip_timestamps',
    'hallucination_silence_threshold',
})


_MLX_MAP = {
    'tiny': 'mlx-community/whisper-tiny',
    'tiny.en': 'mlx-community/whisper-tiny.en-mlx',
    'base': 'mlx-community/whisper-base-mlx',
    'base.en': 'mlx-community/whisper-base.en-mlx',
    'small': 'mlx-community/whisper-small-mlx',
    'small.en': 'mlx-community/whisper-small.en-mlx',
    'medium': 'mlx-community/whisper-medium-mlx',
    'medium.en': 'mlx-community/whisper-medium.en-mlx',
    'large-v1': 'mlx-community/whisper-large-v1-mlx',
    'large-v2': 'mlx-community/whisper-large-v2-mlx',
    'large-v3': 'mlx-community/whisper-large-v3-mlx',
    'large-v3-turbo': 'mlx-community/whisper-large-v3-turbo',
    'distil-whisper-large-v3': 'mlx-community/distil-whisper-large-v3',
    'distil-whisper-medium.en': 'mlx-community/distil-whisper-medium.en',
}


class FasterWhisperBackend:
    def __init__(self, model_name: str, *, device: str, compute_type: str,
                 download_root: str):
        from faster_whisper import WhisperModel
        actual = (model_name.replace('-whisper', '')
                  if model_name.startswith('distil-') else model_name)
        self.model = WhisperModel(
            actual,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
        )

    def transcribe(self, wav_file: str, *, language: Optional[str],
                   prompt: Optional[str], **extra) -> Tuple[Iterator[Segment], float]:
        sets = cfg.parse_ini()
        kwargs = {
            'beam_size': sets.get('beam_size'),
            'best_of': sets.get('best_of'),
            'condition_on_previous_text': sets.get('condition_on_previous_text'),
            'vad_filter': sets.get('vad'),
            'language': language if language and language != 'auto' else None,
            'initial_prompt': prompt,
        }
        kwargs.update(extra)
        segments, info = self.model.transcribe(wav_file, **kwargs)

        def _iter() -> Iterator[Segment]:
            for s in segments:
                yield Segment(start=s.start, end=s.end, text=s.text)

        return _iter(), info.duration


class MlxWhisperBackend:
    def __init__(self, model_name: str):
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "mlx-whisper not installed. Run: pip install mlx-whisper "
                "(Apple Silicon only)"
            ) from e
        self.repo = self._resolve(model_name)

    @staticmethod
    def _resolve(model_name: str) -> str:
        if '/' in model_name:
            return model_name
        if model_name in _MLX_MAP:
            return _MLX_MAP[model_name]
        raise ValueError(
            f"No mlx mapping for model '{model_name}'. "
            f"Use a known short name or a full 'mlx-community/...' repo id."
        )

    def transcribe(self, wav_file: str, *, language: Optional[str],
                   prompt: Optional[str], **extra) -> Tuple[Iterator[Segment], float]:
        import mlx_whisper
        sets = cfg.parse_ini()
        kwargs = {
            'language': language if language and language != 'auto' else None,
            'initial_prompt': prompt,
            'condition_on_previous_text': sets.get('condition_on_previous_text'),
        }
        # mlx-whisper 0.4.3 raises "Beam search decoder is not yet implemented"
        # if beam_size is passed, so we forward only known mlx kwargs and drop
        # the rest (incl. beam_size/best_of/vad_filter and any future
        # faster-whisper-only options).
        for k, v in extra.items():
            if k in _MLX_FORWARDABLE_EXTRAS:
                kwargs[k] = v
        result = mlx_whisper.transcribe(wav_file, path_or_hf_repo=self.repo, **kwargs)
        segments = result.get('segments') or []
        # mlx returns no audio_duration; last segment end is close enough for the progress denominator.
        total_duration = float(segments[-1]['end']) if segments else 0.001

        def _iter() -> Iterator[Segment]:
            for s in segments:
                yield Segment(
                    start=float(s['start']),
                    end=float(s['end']),
                    text=str(s['text']),
                )

        return _iter(), total_duration


def get_backend(model_name: str, engine: Optional[str] = None):
    sets = cfg.parse_ini()
    # Caller may force an engine (e.g. CLI --engine flag); fall back to set.ini default.
    if engine is None:
        engine = sets.get('engine', 'faster-whisper')
    cache_key = f'backend:{engine}:{model_name}'
    # .get() + None-check, not `in`: shibie() sets values to None on idle unload.
    cached = cfg.MODEL_DICT.get(cache_key)
    if cached is not None:
        return cached
    if engine == 'mlx':
        backend = MlxWhisperBackend(model_name)
    else:
        backend = FasterWhisperBackend(
            model_name,
            device=sets.get('devtype'),
            compute_type=sets.get('compute_type'),
            download_root=cfg.ROOT_DIR + '/models',
        )
    cfg.MODEL_DICT[cache_key] = backend
    return backend
