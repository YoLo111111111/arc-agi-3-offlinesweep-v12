from typing import Type, cast

from dotenv import load_dotenv

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
from .templates.offline_sweep_agent import OfflineSweep

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    "offlinesweep": cast(Type[Agent], OfflineSweep),
}

for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

__all__ = [
    "Agent",
    "Playback",
    "Recorder",
    "Swarm",
    "OfflineSweep",
    "AVAILABLE_AGENTS",
]
