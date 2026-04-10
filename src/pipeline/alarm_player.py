import logging

logger = logging.getLogger(__name__)


class AlarmPlayer:
    """Plays and stops a looping alarm sound file via pygame mixer."""

    def __init__(self, sound_path: str) -> None:
        self._playing = False
        try:
            import pygame
            pygame.mixer.init()
            self._sound = pygame.mixer.Sound(sound_path)
        except Exception as e:
            logger.warning("AlarmPlayer: failed to load sound '%s': %s", sound_path, e)
            self._sound = None

    def play(self) -> None:
        """Begin non-blocking looped audio playback if not already playing."""
        if self._sound is not None and not self._playing:
            self._sound.play(loops=-1)
            self._playing = True

    def stop(self) -> None:
        """Stop audio playback if currently playing."""
        if self._sound is not None and self._playing:
            self._sound.stop()
        self._playing = False

    def is_playing(self) -> bool:
        """Return True while audio is playing, False otherwise."""
        return self._playing
