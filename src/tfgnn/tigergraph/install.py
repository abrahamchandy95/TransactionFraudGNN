"""Create and install the query set on a live instance.

`gsql/schema/schema.gsql` is deliberately NOT run here. The graph exists and is
populated; the schema file is a fresh-create with a drop-and-recreate schema
change job, and running it against loaded data would destroy the corpus. It is
applied once, by hand, on an empty instance.

Usage::

    python -m tfgnn.tigergraph.install --check     # what is installed now
    python -m tfgnn.tigergraph.install --dry-run   # order and sizes, no calls
    python -m tfgnn.tigergraph.install             # create + install
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time

from tfgnn.config import resolve
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

#: Creation order, from `gsql/README.md`. The directories group by function --
#: validate/ proves the graph is fit, export/ pages the corpus out, serve/ is
#: the single-seed online path -- but the ORDER here is a dependency order, not
#: an alphabetical one. `install/install_queries.gsql` is last because it
#: compiles everything the preceding files defined; a query cannot be installed
#: before it is created.
QUERY_FILES: tuple[str, ...] = (
    "gsql/validate/operations.gsql",
    "gsql/validate/dataset_management.gsql",
    # Standalone on purpose. It is the only query that uses the GSQL math
    # library (log), so a compile failure there must not take the export
    # surface down with it -- without --fast-bootstrap nothing calls it.
    "gsql/validate/bootstrap_stats.gsql",
    "gsql/export/exports_transactions.gsql",
    "gsql/export/exports_nodes.gsql",
    "gsql/export/exports_relations.gsql",
    # Range-bounded variants of the two heavy page queries. Optional at
    # runtime -- ParallelRemoteSource probes for them and falls back to the
    # keyset pair -- but they must be CREATED here or the probe can never
    # find them, which is the state this file was in when the reader shipped.
    "gsql/export/exports_range.gsql",
    # The fused fill page: transactions + memory endpoints + mature labels in
    # ONE range-bounded call. In its own file because it is SUPERVISION-role --
    # it reads labels -- and exports_range.gsql is pure topology. Probed at
    # runtime exactly like the range pair.
    "gsql/export/exports_fill_fused.gsql",
    "gsql/serve/temporal_context.gsql",
    "gsql/install/install_queries.gsql",
)

#: Substrings that mean the transcript reports a failure. GSQL exits 0 on a
#: compile error and reports it only in the transcript, so the text IS the
#: status: without this, a failed install looks exactly like a successful one.
FAILURE_MARKERS: tuple[str, ...] = (
    "Syntax Error",
    "Semantic Check Error",
    "Semantic Check Fails",
    "failed to install",
    "Failed to install",
    "does not exist",
    "cannot be resolved",
    "Error:",
    "error:",
    "[ERROR]",
)

#: Markers that are noise rather than failure -- matched before FAILURE_MARKERS.
BENIGN: tuple[str, ...] = (
    "error: 0",
    "0 error",
)


class InstallError(RuntimeError):
    pass


@dataclass(slots=True)
class Step:
    path: Path
    transcript: str
    seconds: float

    @property
    def failed(self) -> bool:
        text = self.transcript
        lowered = text.lower()
        if any(b in lowered for b in BENIGN) and not any(
            m in text for m in ("Syntax Error", "Semantic Check Error")
        ):
            return False
        return any(marker in text for marker in FAILURE_MARKERS)


def _statement(path: Path, graphname: str) -> str:
    """Prefix a file with USE GRAPH.

    `conn.gsql` runs in the global scope by default, and every one of these
    files declares queries FOR GRAPH <name> but does not itself switch graphs.
    Without the prefix the first CREATE fails with "not using any graphs",
    which is what the probe observed.
    """
    body = path.read_text(encoding="utf-8")
    return f"USE GRAPH {graphname}\n{body}"


def check(client: Client) -> tuple[frozenset[str], frozenset[str]]:
    """Return (installed, missing) against the registry."""
    installed = client.installed_queries()
    expected = frozenset(queries.BY_NAME)
    return installed & expected, expected - installed


def install(client: Client, dry_run: bool = False) -> list[Step]:
    steps: list[Step] = []
    for rel in QUERY_FILES:
        path = resolve(rel)
        if not path.is_file():
            raise InstallError(f"missing query file: {path}")
        if dry_run:
            print(f"  would run {rel} ({path.stat().st_size:,} bytes)")
            continue

        print(f"  running {rel} ...", flush=True)
        start = time.monotonic()
        transcript = client.gsql(_statement(path, client.graphname))
        step = Step(path=path, transcript=transcript, seconds=time.monotonic() - start)
        steps.append(step)

        if step.failed:
            print(f"\n--- transcript for {rel} ---\n{transcript}\n", file=sys.stderr)
            raise InstallError(
                f"{rel} reported a failure. GSQL exits 0 on a compile error and "
                "reports it only in the transcript, so the text above is the "
                "status. Nothing after this file was attempted."
            )
        print(f"    ok ({step.seconds:.1f}s)")
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report install state and exit")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, make no calls")
    args = parser.parse_args(argv)

    client = Client()
    print(f"graph: {client.graphname}\nhost:  {client.settings.host}\n")

    if args.check or not args.dry_run:
        installed, missing = check(client)
        print(f"installed: {len(installed)}/{len(queries.BY_NAME)}")
        for name in sorted(missing):
            print(f"  MISSING  {name}  ({queries.get(name).source})")
        if args.check:
            return 0 if not missing else 1
        print()

    install(client, dry_run=args.dry_run)

    if not args.dry_run:
        installed, missing = check(client)
        print(f"\ninstalled: {len(installed)}/{len(queries.BY_NAME)}")
        if missing:
            for name in sorted(missing):
                print(f"  STILL MISSING  {name}")
            return 1
        print("all queries installed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
