from __future__ import annotations

import json
from pathlib import Path


class VoiceActorMetadata:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as file:
                self.data = json.load(file)
        else:
            self.data = {}

    def lookup(self, pokemon_name: str, audio_track: str, fallback_track: str = "en") -> dict:
        entry = self.data.get(pokemon_name)
        if entry is None:
            return {
                "pokemon_name": pokemon_name,
                "audio_track": audio_track,
                "voice_actor": "not found in metadata",
                "found": False,
            }

        voice_actor = entry.get(audio_track)
        used_track = audio_track
        if voice_actor is None:
            voice_actor = entry.get(fallback_track)
            used_track = fallback_track
        if voice_actor is None and entry:
            used_track, voice_actor = next(iter(entry.items()))
        if voice_actor is None:
            voice_actor = "not found for selected audio track"

        return {
            "pokemon_name": pokemon_name,
            "audio_track": used_track,
            "voice_actor": voice_actor,
            "found": True,
        }
