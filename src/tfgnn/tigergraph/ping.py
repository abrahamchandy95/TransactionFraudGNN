"""Is the instance alive, and what is it doing? Cheap enough to run mid-run.

Deliberately issues NO installed query. `echo` and `getVer` are REST endpoints
that do not touch the graph, so this adds no load to a training job already
paging the event stream -- which matters, because the moment you want this is
exactly when the instance is busy and you must not make it worse.
"""

import argparse
import time

from tfgnn.tigergraph.client import Client


def probe(client: Client) -> dict:
    out: dict = {}
    started = time.monotonic()
    try:
        out["echo"] = client.conn.echo()
        out["echo_ms"] = round((time.monotonic() - started) * 1000, 1)
    except Exception as exc:
        out["echo"] = f"FAILED: {type(exc).__name__}: {exc}"
    try:
        out["version"] = client.conn.getVer()
    except Exception as exc:
        out["version"] = f"unavailable: {type(exc).__name__}"
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--watch",
        type=float,
        default=0.0,
        help="repeat every N seconds instead of probing once",
    )
    args = parser.parse_args(argv)

    client = Client()
    print(f"host  {client.settings.host}\ngraph {client.graphname}\n")
    while True:
        result = probe(client)
        alive = not str(result.get("echo", "")).startswith("FAILED")
        stamp = time.strftime("%H:%M:%S")
        print(
            f"[{stamp}] {'ALIVE' if alive else 'NOT RESPONDING'}  "
            f"rtt {result.get('echo_ms', '?')} ms  version {result.get('version')}"
        )
        if not alive:
            print(f"          {result['echo']}")
        if args.watch <= 0:
            return 0 if alive else 1
        time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
