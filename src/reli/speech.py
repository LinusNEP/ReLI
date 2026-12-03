"""Speech recognition (I2Face): c_t = ASR(c_v, l).

Backends:
* ``browser``        - recognition happens in the web browser (Web Speech API);
* ``faster_whisper`` - local Whisper (CTranslate2), detects the spoken language;
* ``openai``         - OpenAI-compatible ``/audio/transcriptions`` endpoint (uses ``speech.model``
  and the ``llm`` connection settings).
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

from .config import ReLIConfig

log = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str
    language: str | None = None  # ISO 639-1 when the backend reports it


class Transcriber:
    def transcribe(
        self, audio: bytes, filename: str = "speech.webm", language: str | None = None
    ) -> Transcript:
        raise NotImplementedError


class FasterWhisperTranscriber(Transcriber):
    def __init__(self, cfg: ReLIConfig):
        from faster_whisper import WhisperModel

        from .perception.detectors import resolve_device

        device = resolve_device(cfg.speech.device)
        device = "cuda" if device == "cuda" else "cpu"
        self.model = WhisperModel(
            cfg.speech.model, device=device, compute_type=cfg.speech.compute_type
        )
        log.info("faster-whisper %s on %s", cfg.speech.model, device)

    def transcribe(
        self, audio: bytes, filename: str = "speech.webm", language: str | None = None
    ) -> Transcript:
        segments, info = self.model.transcribe(
            io.BytesIO(audio),
            language=language.split("-")[0] if language else None,
            vad_filter=True,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text, info.language)


class OpenAITranscriber(Transcriber):
    def __init__(self, cfg: ReLIConfig):
        from openai import OpenAI

        self.model = cfg.speech.model
        self.client = OpenAI(
            api_key=cfg.llm.api_key() or ("unused" if cfg.llm.base_url else None),
            base_url=cfg.llm.base_url or None,
            timeout=cfg.llm.timeout_s,
        )

    def transcribe(
        self, audio: bytes, filename: str = "speech.webm", language: str | None = None
    ) -> Transcript:
        kwargs = {"model": self.model, "file": (filename, audio)}
        if language:
            kwargs["language"] = language.split("-")[0]
        result = self.client.audio.transcriptions.create(**kwargs)
        return Transcript(
            str(getattr(result, "text", result)).strip(), getattr(result, "language", None)
        )


def build_transcriber(cfg: ReLIConfig) -> Transcriber | None:
    if cfg.speech.backend == "faster_whisper":
        try:
            return FasterWhisperTranscriber(cfg)
        except ImportError as exc:
            raise ImportError(
                "speech.backend 'faster_whisper' needs: pip install 'reli-robot[speech]'"
            ) from exc
    if cfg.speech.backend == "openai":
        return OpenAITranscriber(cfg)
    return None
