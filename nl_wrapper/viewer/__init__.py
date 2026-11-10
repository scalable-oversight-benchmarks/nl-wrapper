"""Interactive viewer for probability-flow 1.x (causal-graph) decorations.

One self-contained HTML page: pf's own tree picture (`cg_tree`, invisible
hit areas laid over every item) or, without matplotlib,
nl-wrapper's plain layered SVG (causes above effects, the hypothesis
highlighted, evidence nodes as small squares beside their claim, gates as
dashed arrows onto the midpoint of the edge they modulate, constitutive
links as dotted lines into a definitional whole). Click any node, edge,
gate, constituent link or evidence node to read its decorated text in the
side panel — the starting-credence blurb, the two-factor relation, the
gated pair, the part's role, the observation and its two likelihoods — with
the numbers the text has to land (docs/document-format.md, "The arithmetic behind the numbers")
and pf's enumerator posteriors
under the document's recorded observations and with nothing observed.

    write_viewer(document_or_dir, "viewer.html", title=...)

Reads the decorated document itself (`decorated-causal-graph.json`; a dict,
JSON text, a path, or an output folder holding it): the text from its
names, descriptions and `metadata.decorations`, the numbers from pf
through the adapter (`causal_graph.load`). An undecorated causal-graph
document renders as a skeleton. With the run's QC report (`qc_report.json`
beside the document, or `qc_report=`) the page also gets a QC issues list
(`issues`): every record of the report's `final` section by kind of
check, each kind with what it checks, each issue with its status and links
to every item it names; an item's panel shows the issues that name it.

The OUTSIDER's viewer (final-viewer.html, `outsider`) is the same page in
another mode: built from the final graph, its issues file and its ledger
alone, worded for a reader who knows nothing of the pipeline, with the
issues to look at first on top and the rest folded.
Command line:

    python -m nl_wrapper.viewer <decorated-dir | document.json> \
        [-o viewer.html] [--title "..."] [--layout tree|layered] [--qc qc_report.json]
"""

from .layout import (  # noqa: F401  (the package's API)
    CELL_W,
    EV_H,
    EV_W,
    NODE_H,
    NODE_W,
    PAD,
    ROW_H,
    layout,
    prepare,
)
from .outsider import (  # noqa: F401  (the package's API)
    JS_FINAL,
    final_issues,
)
from .page import (  # noqa: F401  (the package's API)
    CSS,
    JS_CORE,
    JS_QC,
    JS_RUN,
    build_html,
)
from .qc_issues import (  # noqa: F401  (the package's API)
    CONFIRM_RULE,
    ISSUE_KINDS,
    ISSUE_STATUS,
    issues,
)
from .svg import (  # noqa: F401  (the package's API)
    render_svg,
)
from .write import (  # noqa: F401  (the package's API)
    main,
    write_pictures,
    write_viewer,
)
