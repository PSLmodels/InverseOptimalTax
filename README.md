# InverseOptimalTax
This repository contains code and documentation for an model of inverse optimal taxation written in Python.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) to manage Python, the
package's dependencies, and the virtual environment.  You do not need
Anaconda or a separately installed Python.

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/),
   e.g. on macOS or Linux:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and create the environment:

   ```
   git clone https://github.com/PSLmodels/InverseOptimalTax.git
   cd InverseOptimalTax
   uv sync
   ```

`uv sync` downloads the right version of Python (see `.python-version`),
creates a virtual environment in `.venv/`, and installs the `iot` package
(in editable mode) together with the exact dependency versions recorded
in `uv.lock`.  This includes everything needed to run the tests and the
Jupyter notebooks.

## Running the code

Prefix a command with `uv run` to run it inside the project environment
(there is no environment to activate):

```
uv run python examples/example.py     # run the example script
uv run pytest                         # run the tests
uv run black -l 79 .                  # format the code
```

If you prefer an activated environment, `source .venv/bin/activate`
(`.venv\Scripts\activate` on Windows) and then use `python`, `pytest`,
etc. as usual.

## Running the Jupyter notebooks

The notebooks are in `examples/` and
`docs/book/content/example/IOT_example.ipynb`.

**JupyterLab.** From the repository root:

```
uv run jupyter lab
```

then open a notebook from the file browser.  The default "Python 3
(ipykernel)" kernel is the project environment, so `import iot` works with
no further setup.  If a notebook asks you to pick a kernel (some were saved
with a kernel named `iot-dev`), choose "Python 3 (ipykernel)".

**VS Code.** Run `uv sync` once, open the repository folder, open a
notebook, click "Select Kernel" → "Python Environments", and choose the
interpreter in `.venv`.

**From the command line.** To execute a notebook from top to bottom
and save the result as a new file:

```
uv run jupyter nbconvert --to notebook --execute --output executed.ipynb examples/ComparingCandidatePlatforms.ipynb
```

Things to know about the notebooks:

* They read policy reform files from GitHub, so you need an internet
  connection.
* The notebooks that save figures (`NTA_presentation_figures.ipynb`
  and `Simulate_all_policies.ipynb`) write image files to an
  `examples/plots/` folder using
  [Kaleido](https://github.com/plotly/Kaleido), which requires Google
  Chrome or Chromium.  If you do not have Chrome installed, run
  `uv run plotly_get_chrome` once.
* The notebooks use the CPS file that is included with Tax-Calculator.
  To use the IRS Public Use File instead (`data="PUF"`), put your copy
  of `puf.csv` in the directory you start Jupyter from.  `puf.csv` is
  in `.gitignore`; please do not commit it.

## Building the documentation

```
uv sync --group docs
uv run jb build docs/book
```

The HTML is written to `docs/book/_build/html`.

## Managing dependencies

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.
Both files are tracked by Git; commit them together when you change
dependencies.

```
uv add <package>             # add a dependency of the iot package
uv add --group dev <package> # add a development-only dependency
uv lock --upgrade            # update all packages to their latest allowed versions
uv sync                      # make your environment match uv.lock
```

Tax-Calculator is held at version 4.x (and pandas at 2.x, which
Tax-Calculator 4.x requires) because Tax-Calculator 5.0 removed policy
parameters that are used in the reform files the examples rely on.
