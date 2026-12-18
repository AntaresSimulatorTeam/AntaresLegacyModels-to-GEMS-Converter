# AntaresLegacyModels-to-GEMS-Converter

[![License: MPL v2](https://img.shields.io/badge/License-MPLv2-blue.svg)](https://www.mozilla.org/en-US/MPL/2.0/)
[![Python](https://img.shields.io/badge/python-3.x-blue.svg)](https://www.python.org/)

A Python tool that converts [Antares Simulator](https://antares-simulator.readthedocs.io/en/latest/) legacy studies into the [GEMS](https://gems-energy.readthedocs.io/en/latest/) format.

## Background

[Antares Simulator](https://antares-simulator.readthedocs.io/en/latest/) is an open-source power system simulator developed by RTE to assess the adequacy and economic performance of interconnected energy systems. Historically, the mathematical models of its components — thermal clusters, hydro units, short-term storage, and so on — were defined implicitly inside the solver's code.

[GEMS](https://gems-energy.readthedocs.io/en/latest/) (Generic Energy Modelling Scheme) is a high-level modelling language that brings these model definitions out of the codebase and into plain YAML files, where variables, parameters, and constraints are expressed using natural mathematical syntax. A GEMS model library can be used directly with [Antares Simulator's dynamic modeler](https://antares-simulator.readthedocs.io/en/latest/user-guide/modeler/01-overview-modeler/) or with the [GemsPy](https://github.com/AntaresSimulatorTeam/GemsPy) Python interpreter.

## Purpose

This tool automates the translation of Antares Simulator studies into valid GEMS system files (YAML), making it straightforward to migrate existing studies to the new modelling framework — with no manual rewriting required.

## Installation

Requires Python 3.11+.

**From PyPI:**

```bash
pip install antares-legacy-gems-converter
```

**From source (for development):**

Requires [uv](https://docs.astral.sh/uv/). Python library versions are pinned in `pyproject.toml` and locked in `uv.lock` (see [COMPATIBILITY.md](COMPATIBILITY.md#python-library-dependencies)).

```bash
git clone https://github.com/AntaresSimulatorTeam/AntaresLegacyModels-to-GEMS-Converter.git
cd AntaresLegacyModels-to-GEMS-Converter
uv sync --group dev
```

## Usage

First, fill in a configuration file (INI format):

```ini
[study]
study_path  = /path/to/your/antares-study
# Folder of the converted study itself, absent or empty
output_path = /path/to/output/my_study_converted
lib_paths   = /path/to/antares_legacy_models.yml
mode        = FULL
# Optional: folder of the files that templates read with external-data
external_data_folder = /path/to/external-data
# Optional: the models to convert, by template name or pattern: thermal*
# (thermal_accurate, thermal_milp, thermal_fast and thermal_must_run), misc_gen_* (one
# template per misc-gen column)
model_list  = area, load, thermal*
```

Without `model_list`, the converter converts the Antares historic models:

- **FULL** mode: all of them;
- **HYBRID** mode: all of them except `area`.

To use your own conversion templates (`*.yml`), add their folder to `[study]`:

```ini
template_folder = /path/to/my_templates
```

`model_list` is then required. A template cannot reuse a built-in name: to adapt one, copy it under a new name (e.g. `my_thermal`) and list the copy instead of the original. The model libraries of your templates go in `lib_paths`.

To convert again into the same folder, add `overwrite = true` to `[study]`. **It first deletes the whole `output_path` folder, whatever it contains** (simulation results, other studies...). It is refused if this would delete the source study, a library, the `external_data_folder` or the `modeler-scenariobuilder.dat` given below.

To give your own `modeler-scenariobuilder.dat`, whose scenario groups override those inferred from the legacy scenario builder (see [Scenario groups](docs/scenario-groups.md)), add to `[study]`:

```ini
modeler_scenario_builder_file = /path/to/modeler-scenariobuilder.dat
```

In **HYBRID** mode, the whole study is copied by default. To copy only what the conversion and the simulation need, add:

```ini
[hybrid]
# Optional, default true; false copies only study.antares, settings/, input/,
# user/expansion/ and the root .yml files (skips output/, logs/...)
copy_all = false
```

Then run the converter:

```bash
antares-to-gems --conf path/to/config.ini --logging path/to/output.log
```

The `--conf` and `--logging` arguments are optional — they default to `data/config.ini` and `data/logging.log` respectively.

## Documentation

- [Scenario groups](docs/scenario-groups.md): how the converter gives each GEMS component its scenario group, from the legacy scenario builder or from your own `modeler-scenariobuilder.dat`.

## Related projects

| Project | Description |
|---|---|
| [Antares Simulator](https://github.com/AntaresSimulatorTeam/Antares_Simulator) | Open-source power system simulator |
| [GEMS](https://gems-energy.readthedocs.io/en/latest/) | Graph-based algebraic modelling language |
| [GemsPy](https://github.com/AntaresSimulatorTeam/GemsPy) | Python interpreter for the GEMS modelling framework |
| [PyPSA-to-GEMS-Converter](https://github.com/AntaresSimulatorTeam/PyPSA-to-GEMS-Converter) | Converter from PyPSA models to GEMS format |

## License

[Mozilla Public License v2.0](LICENSE)
