"""CLI entrypoint for `python -m colab_runner`."""

import sys

from colab_runner.cli import main

if __name__ == "__main__":
    sys.exit(main())
