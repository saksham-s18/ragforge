"""Controlled failure injection that never touches shared infrastructure.

``FaultProxy`` is a TCP proxy owned by the benchmark, running on its own thread and event
loop. Processes under test are pointed at the proxy instead of the real service; the
proxy can then simulate an outage of that service *for those processes only*:

* ``down()``  - drop every open connection and refuse new ones (service crashed);
* ``up()``    - forward again (service recovered).

The real PostgreSQL/Qdrant containers keep running and serving everyone else.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from dataclasses import dataclass, field


@dataclass
class FaultProxy:
    target_host: str
    target_port: int
    listen_port: int = 0
    _loop: asyncio.AbstractEventLoop | None = None
    _server: asyncio.base_events.Server | None = None
    _thread: threading.Thread | None = None
    _available: bool = True
    _writers: set[asyncio.StreamWriter] = field(default_factory=set)
    connections_total: int = 0
    refused_total: int = 0

    def start(self) -> int:
        ready = threading.Event()

        def runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            async def boot() -> None:
                self._server = await asyncio.start_server(
                    self._handle, "127.0.0.1", self.listen_port
                )
                self.listen_port = int(self._server.sockets[0].getsockname()[1])
                ready.set()

            loop.run_until_complete(boot())
            loop.run_forever()
            # Drain connection handlers so none is destroyed while pending.
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

        self._thread = threading.Thread(target=runner, daemon=True, name="fault-proxy")
        self._thread.start()
        if not ready.wait(10):
            raise RuntimeError("fault proxy failed to start")
        return self.listen_port

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while self._available:
                data = await reader.read(65536)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    async def _handle(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        if not self._available:
            self.refused_total += 1
            client_writer.close()
            return
        try:
            up_reader, up_writer = await asyncio.open_connection(self.target_host, self.target_port)
        except OSError:
            client_writer.close()
            return
        self.connections_total += 1
        self._writers.update({client_writer, up_writer})
        try:
            await asyncio.gather(
                self._pipe(client_reader, up_writer), self._pipe(up_reader, client_writer)
            )
        finally:
            self._writers.difference_update({client_writer, up_writer})

    def _call(self, fn: object) -> None:
        assert self._loop is not None
        done = threading.Event()

        def wrapped() -> None:
            try:
                fn()  # type: ignore[operator]
            finally:
                done.set()

        self._loop.call_soon_threadsafe(wrapped)
        done.wait(10)

    def down(self) -> None:
        def cut() -> None:
            self._available = False
            for writer in list(self._writers):
                with contextlib.suppress(Exception):
                    writer.transport.abort()
            self._writers.clear()

        self._call(cut)

    def up(self) -> None:
        def restore() -> None:
            self._available = True

        self._call(restore)

    def stop(self) -> None:
        if self._loop is None:
            return

        def shutdown() -> None:
            if self._server is not None:
                self._server.close()
            for writer in list(self._writers):
                with contextlib.suppress(Exception):
                    writer.transport.abort()
            assert self._loop is not None
            self._loop.stop()

        self._loop.call_soon_threadsafe(shutdown)
        if self._thread is not None:
            self._thread.join(timeout=10)
