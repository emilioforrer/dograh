"""Soniox STT that drops empty interim transcriptions.

Soniox sometimes sends an interim transcription whose text is empty or only
whitespace in the middle of a turn (e.g. after a finalize, with only a space
token left). ``MinWordsUserTurnStartStrategy`` counts 0 words in it and calls
``trigger_reset_aggregation``, which wipes what the caller already said: the
first half of a dictated e-mail was lost that way. Deepgram never pushes empty
interims, so dropping them matches what the other STTs deliver.

Endpoint detection as a backstop for the local VAD is pipecat's own behavior
since v1.16 (pipecat-ai/pipecat#6537); no Dograh override is needed.
"""

from loguru import logger
from pipecat.frames.frames import Frame, InterimTranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.soniox.stt import SonioxSTTService


class DograhSonioxSTTService(SonioxSTTService):
    """SonioxSTTService that never pushes empty interim transcriptions."""

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, InterimTranscriptionFrame) and not (frame.text or "").strip():
            logger.debug(f"{self}: dropping empty interim transcription {frame.text!r}")
            return
        await super().push_frame(frame, direction)
