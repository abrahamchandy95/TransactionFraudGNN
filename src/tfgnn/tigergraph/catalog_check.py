"""Three lists must agree, and nothing was checking that they did.

A query is usable only if it appears in all three of:

    queries.BY_NAME                     the Python registry `Query.bind` reads
    a file in install.QUERY_FILES       the GSQL that CREATEs the body
    gsql/install/install_queries.gsql   the INSTALL list that compiles it

Miss the registry and Python cannot name it. Miss the CREATE and INSTALL fails.
Miss the INSTALL list and it is created but never compiled, so it is absent from
`installed_queries()` and any probe for it silently takes the fallback.

That last one is not hypothetical: `tfgnn_export_transactions_range` and
`tfgnn_export_memory_relations_range` shipped CREATEd but unregistered and
uninstalled, so the parallel reader's probe could never find them and the
range-bounded predicate they exist to provide was unreachable. Nothing failed --
it just quietly did the slower thing forever.

Offline. Reads files, makes no connection.
"""

import pathlib
import re
import sys

from tfgnn.tigergraph import queries
from tfgnn.tigergraph.install import QUERY_FILES

INSTALL_LIST = "gsql/install/install_queries.gsql"


def audit() -> dict[str, set[str]]:
    created: set[str] = set()
    for rel in QUERY_FILES:
        text = pathlib.Path(rel).read_text()
        created |= set(
            re.findall(r"CREATE OR REPLACE (?:DISTRIBUTED )?QUERY (\w+)", text)
        )
    installed = set(
        re.findall(r"^\s+(tfgnn_\w+),?$", pathlib.Path(INSTALL_LIST).read_text(), re.M)
    )
    registered = set(queries.BY_NAME)
    return {
        "registered but never CREATEd": registered - created,
        "CREATEd but not in the INSTALL list": created - installed,
        "in the INSTALL list but not registered": installed - registered,
    }


def main(argv: list[str] | None = None) -> int:
    problems = audit()
    total = sum(len(v) for v in problems.values())
    if not total:
        print(f"  query catalog: {len(queries.BY_NAME)} queries, all three lists agree")
        return 0
    for label, names in problems.items():
        if names:
            print(f"  {label}: {sorted(names)}", file=sys.stderr)
    print(
        "\nA query missing from the INSTALL list is the quiet one: it is created "
        "but never compiled, so every probe for it takes the fallback and "
        "nothing ever reports an error.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
