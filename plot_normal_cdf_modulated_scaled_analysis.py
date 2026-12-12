"""Standalone entry point for the normal-CDF EAF analysis plot."""

from pathlib import Path
from runpy import run_path
from typing import Callable, cast


def main() -> None:
    directory = Path(__file__).resolve().parent
    source = directory / "EAF COMPARETIVE GRAPH -code-.py"
    plot_namespace = run_path(str(source), run_name="eaf_plot_source")
    plot_function = cast(
        Callable[[str, bool], None],
        plot_namespace["plot_normal_cdf_modulated_scaled_analysis"],
    )
    output = directory / "normal_cdf_modulated_scaled_analysis_generated.png"
    plot_function(str(output), False)


if __name__ == "__main__":
    main()
