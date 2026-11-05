"""Entry point: `python -m nl_wrapper run.toml [--set section.key=value ...]`
(the config runner, nl_wrapper.runner)."""
import sys

from .runner import main

if __name__ == "__main__":
    sys.exit(main())
