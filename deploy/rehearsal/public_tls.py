"""Helper of public_tls.sh, run inside the RAGForge image.

relay PORT=ADDRESS...   speaks PostgreSQL's request for TLS on PORT, then passes everything on to
                        port 443 of ADDRESS: for a PostgreSQL client, a public web server becomes a
                        PostgreSQL server with a publicly trusted certificate
asyncpg HOST PORT       connects as RAGForge does; prints "trusted" or "refused: REASON"
qdrant HOST             the same for the Qdrant client
kafka HOST              the same for the Kafka client
"""

import asyncio
import ssl
import sys

from ragforge.core.config import Settings


async def relay(*targets: str) -> None:
    async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()

    def handler(address: str):
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.readexactly(8)
            except asyncio.IncompleteReadError:
                return
            writer.write(b"S")
            far_reader, far_writer = await asyncio.open_connection(address, 443)
            await asyncio.gather(pump(reader, far_writer), pump(far_reader, writer))

        return handle

    for target in targets:
        port, _, address = target.partition("=")
        await asyncio.start_server(handler(address), "0.0.0.0", int(port))  # noqa: S104
    await asyncio.Event().wait()


def verdict(exc: BaseException | None) -> str:
    """A refused certificate, wherever a library has wrapped it, or none."""
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, ssl.SSLCertVerificationError):
            return f"refused: {seen.verify_message}"
        if "CERTIFICATE_VERIFY_FAILED" in str(seen):
            return f"refused: {str(seen)[-120:]}"
        seen = seen.__cause__ or seen.__context__
    # The web server does not speak the protocol, so an error after the handshake is expected.
    return f"trusted (then {type(exc).__name__})"


async def asyncpg(host: str, port: str) -> str:
    from ragforge.adapters.postgres import create_postgres_engine

    url = f"postgresql://nobody:nothing@{host}:{port}/none"
    engine = create_postgres_engine(Settings(database_url=url, database_ssl_mode="verify-full"))
    try:
        async with asyncio.timeout(15), engine.connect():
            pass
    except TimeoutError:
        raise
    except Exception as exc:
        return verdict(exc)
    raise SystemExit("connected to a web server as if it were PostgreSQL")


async def qdrant(host: str) -> str:
    from qdrant_client import AsyncQdrantClient

    client = AsyncQdrantClient(url=f"https://{host}:443", check_compatibility=False, timeout=15)
    try:
        await client.get_collections()
    except Exception as exc:
        return verdict(exc)
    finally:
        await client.close()
    raise SystemExit("a web server answered like Qdrant")


async def kafka(host: str) -> str:
    from aiokafka.conn import create_conn

    from ragforge.adapters.kafka import KafkaSecurity

    options = KafkaSecurity(protocol="SSL").client_kwargs()
    try:
        connection = await create_conn(host, 443, request_timeout_ms=15000, **options)
        connection.close()
    except Exception as exc:
        return verdict(exc)
    return "trusted"


if __name__ == "__main__":
    command = {"relay": relay, "asyncpg": asyncpg, "qdrant": qdrant, "kafka": kafka}[sys.argv[1]]
    answer = asyncio.run(command(*sys.argv[2:]))
    print(answer)
    sys.exit(0 if answer and answer.startswith("trusted") else 1)
