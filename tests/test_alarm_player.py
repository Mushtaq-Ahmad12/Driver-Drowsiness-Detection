"""Unit tests for AlarmPlayer (Requirements 6.1–6.4)."""
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.alarm_player import AlarmPlayer


def _make_player(sound_path: str = "alarm.wav"):
    """Create an AlarmPlayer with pygame fully mocked."""
    mock_sound = MagicMock()
    mock_mixer = MagicMock()
    mock_mixer.Sound.return_value = mock_sound
    mock_pygame = MagicMock()
    mock_pygame.mixer = mock_mixer

    with patch.dict("sys.modules", {"pygame": mock_pygame}):
        player = AlarmPlayer(sound_path)

    # Attach mocks for assertions
    player._mock_sound_obj = mock_sound
    player._mock_mixer = mock_mixer
    return player


class TestAlarmPlayerInit:
    def test_sound_loaded_successfully(self):
        player = _make_player()
        assert player._sound is not None

    def test_not_playing_after_init(self):
        player = _make_player()
        assert player.is_playing() is False

    def test_graceful_degradation_on_pygame_error(self):
        with patch.dict("sys.modules", {"pygame": None}):
            player = AlarmPlayer("alarm.wav")
        assert player._sound is None
        assert player.is_playing() is False

    def test_graceful_degradation_on_sound_load_error(self):
        mock_mixer = MagicMock()
        mock_mixer.Sound.side_effect = Exception("bad file")
        mock_pygame = MagicMock()
        mock_pygame.mixer = mock_mixer

        with patch.dict("sys.modules", {"pygame": mock_pygame}):
            player = AlarmPlayer("nonexistent.wav")

        assert player._sound is None
        assert player.is_playing() is False


class TestAlarmPlayerPlay:
    def test_play_starts_looped_audio(self):
        player = _make_player()
        player.play()
        player._mock_sound_obj.play.assert_called_once_with(loops=-1)

    def test_play_sets_playing_true(self):
        player = _make_player()
        player.play()
        assert player.is_playing() is True

    def test_play_does_not_restart_if_already_playing(self):
        player = _make_player()
        player.play()
        player.play()
        player._mock_sound_obj.play.assert_called_once()

    def test_play_does_nothing_when_sound_is_none(self):
        player = AlarmPlayer.__new__(AlarmPlayer)
        player._sound = None
        player._playing = False
        player.play()  # should not raise
        assert player.is_playing() is False


class TestAlarmPlayerStop:
    def test_stop_calls_sound_stop(self):
        player = _make_player()
        player.play()
        player.stop()
        player._mock_sound_obj.stop.assert_called_once()

    def test_stop_sets_playing_false(self):
        player = _make_player()
        player.play()
        player.stop()
        assert player.is_playing() is False

    def test_stop_when_not_playing_does_not_call_sound_stop(self):
        player = _make_player()
        player.stop()
        player._mock_sound_obj.stop.assert_not_called()

    def test_stop_sets_playing_false_even_when_sound_is_none(self):
        player = AlarmPlayer.__new__(AlarmPlayer)
        player._sound = None
        player._playing = True
        player.stop()
        assert player.is_playing() is False


class TestAlarmPlayerIsPlaying:
    def test_is_playing_false_initially(self):
        player = _make_player()
        assert player.is_playing() is False

    def test_is_playing_true_after_play(self):
        player = _make_player()
        player.play()
        assert player.is_playing() is True

    def test_is_playing_false_after_stop(self):
        player = _make_player()
        player.play()
        player.stop()
        assert player.is_playing() is False
