"""Asyncio TCP bridge for MATLAB/Simulink HITL simulations.

Wire protocol (house):
  Client (Simulink) sends ASCII whitespace-separated floats, typically 13 fields:
    counter Tin1 PMV1 Ha1 Tdes1 Tin2 PMV2 Ha2 Tdes2 Tin3 PMV3 Ha3 Tdes3
  Server replies with ASCII setpoint string (scalar for house).

Port defaults to 8081 to match the original experiments.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class HouseObservation:
    counter: int
    tin: list
    pmv: list
    activity: list
    tdes: list
    raw: list


class Controller(ABC):
    """Decision policy called on each Simulink message."""

    @abstractmethod
    def on_observation(self, obs: HouseObservation) -> Optional[Union[str, float, int]]:
        """Return setpoint to send, or None to skip a write."""


def parse_house_message(text: str) -> Optional[HouseObservation]:
    parts = text.split()
    if len(parts) < 13:
        return None
    vals = parts[:13]
    try:
        counter = int(float(vals[0]))
        tin = [float(vals[1]), float(vals[5]), float(vals[9])]
        pmv = [float(vals[2]), float(vals[6]), float(vals[10])]
        activity = [int(float(vals[3])), int(float(vals[7])), int(float(vals[11]))]
        tdes = [float(vals[4]), float(vals[8]), float(vals[12])]
    except (TypeError, ValueError):
        return None
    return HouseObservation(
        counter=counter, tin=tin, pmv=pmv, activity=activity, tdes=tdes, raw=vals
    )


class SimulinkTCPServer:
    """asyncio TCP server that forwards decoded observations to a Controller."""

    def __init__(
        self,
        controller: Controller,
        host: str = "localhost",
        port: int = 8081,
        chunk_size: int = 512,
    ):
        self.controller = controller
        self.host = host
        self.port = port
        self.chunk_size = chunk_size
        self._server: Optional[asyncio.AbstractServer] = None

    async def handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        peer = writer.get_extra_info("peername")
        logger.info("Simulink client connected: %s", peer)
        try:
            while True:
                data = await reader.read(self.chunk_size)
                if not data:
                    break
                text = data.decode("utf-8", errors="replace")
                logger.debug("recv (%d): %s", len(data), text.strip())
                obs = parse_house_message(text)
                if obs is None:
                    logger.warning("Failed to parse message: %r", text[:120])
                    continue
                setpoint = self.controller.on_observation(obs)
                if setpoint is None:
                    continue
                payload = str(setpoint).encode("ascii")
                writer.write(payload)
                await writer.drain()
                logger.debug("sent setpoint: %s", setpoint)
        except ConnectionResetError:
            logger.info("Client reset connection: %s", peer)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            logger.info("Client disconnected: %s", peer)

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self.handle_client, self.host, self.port
        )
        sockets = self._server.sockets or []
        addrs = ", ".join(str(s.getsockname()) for s in sockets)
        logger.info("Listening on %s (awaiting Simulink TCP client)", addrs)
        async with self._server:
            await self._server.serve_forever()

    def run(self) -> None:
        asyncio.run(self.start())
