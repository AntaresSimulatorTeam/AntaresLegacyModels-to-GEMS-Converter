# AGENTS.md

This file provides guidance to AI coding agents (LLMs, copilots, code assistants) when working with this repository. It is tool-agnostic and should be read by any AI agent before making changes.

---

## Project Overview

**AntaresLegacyModels-to-GEMS-Converter** converts [Antares Simulator](https://antares-simulator.readthedocs.io/) legacy studies into the [GEMS](https://gems-energy.readthedocs.io/) format. It takes mathematical models that were historically embedded in the Antares solver code (thermal clusters, links, short-term storage, batteries, renewables, load/solar/wind, hydro, misc gen) and produces explicit GEMS YAML system files and timeseries data.

Repository: `AntaresSimulatorTeam/AntaresLegacyModels-to-GEMS-Converter` — License: MPL 2.0

---

## Directory Layout

```
src/antares_gems_converter/
  input_converter/
    src/
      main.py                  # Command line interface entry point 
      converter.py             # AntaresStudyConverter orchestrator:
- Reads an Antares study (full or hybrid mode)
- `apply_conversion_template()` applies one template to the study and returns a `SystemFragment` (see "Template loop")
- `__init__` selects the templates to convert (`_select_templates()`, see "Two Conversion Modes") before copying the study, so an invalid template or unknown name fails first; `check_templates()` checks them against the lib files and the study (`include` entries)
- `system_and_scenario_groups(templates)` converts the templates and returns the GEMS system with its scenario groups; it writes no output file other than the data series
- Full: also converts areas themselves into GEMS components
- `process_all()` copies the libraries, writes modeler-scenariobuilder.dat, deletes the converted legacy objects (hybrid), dumps output/input/system.yml and writes optim-config.yml

      templates.py - finds the YAML templates by their `name` (`available_templates()`: the built-in ones of the two folders of `model_configuration/`, then those of the user `template_folder`; a user template cannot have the name of a built-in one); `select_templates()` keeps those that `models_to_convert` lists, by name or pattern; `StudyObject` (a link, area, cluster, binding constraint or occurrence of a short-term storage constraint; `substitutions()` gives its values for the placeholders a template parameter declares); `study_objects()` yields the objects a template is instantiated for: none if the study settings match a `{type: study}` entry of its `exclude` (`excluding_study_entry()`), else those matching its `include` (`matches()`), if any, minus those matching its `exclude` and the disabled clusters; `check_include_matches_study()` fails on an `include` entry (of the template parameter or a term parameter) that matches no object of the study; `check_storage_constraints_converted()` fails on a short-term storage converted without its additional constraints
      checks.py - checks the templates against the provided lib files (model ids, and parameter/property ids in both directions)
      scenario_builder.py - reads the legacy scenario builder: `legacy_sb_sources()` gives the legacy objects a component reads, `read_legacy_sb_entries()` their entries (an object missing from the study raises a `ValueError`), `year_ts()` checks they cover every MC year; reads a user modeler-scenariobuilder.dat (`read_user_scenario_builder()`, `user_group_years()`, `check_user_groups_cover()`), clears the legacy entries of deleted objects, writes modeler-scenariobuilder.dat (user lines + generated lines)
      deletion.py - hybrid mode: deletes (or blanks) the converted Antares objects from the study copy in-place
      optim_config.py - writes the default optim-config.yml unless one exists


      parsing.py - Pydantic models for YAML conversion templates
- ConversionTemplate / TemplateInstance / ObjectKind - see "Template loop"; templates are validated at load
- ParameterConversionConfig - parameter source: constant (float), object (optional column), or external data (`ExternalData`: a series file, optional column, or a `TableCell` of a keyed table), + optional operation; exactly one source, a known object type and a column >= 0, checked at load
- PropertyConversionConfig - property source (similar to ParameterConversionConfig; result always converted to string)
- Operation - max / multiply_by / divide_by on a value, a timeseries or a matrix of several columns (max: the maximum of all its values); the operand is a constant, another parameter id, or an `object-properties` scalar read from the study, or a list of these applied in turn
- parse_conversion_template() - YAML file → ConversionTemplate
- parse_library() - GEMS library YAML file → LibrarySchema (raises ValueError naming the file)
      config.py  - lookup dictionaries used by the converter

-   `TEMPLATE_CLUSTER_TYPE_TO_GET/DELETE_METHOD` - maps thermal/renewable/st_storage → antares-craft area methods
- `STUDY_LEVEL_GET/DELETION` - maps `area/link/binding_constraint` → study-level methods
- `MATRIX_TYPES_TO_GET/SET_METHOD` - maps `load/solar/wind/misc_gen` → timeseries get/set methods
- `HYDRO_TYPE_TO_SET_METHOD` - maps hydro field names → antares-craft hydro setter methods
- `BLANKED_LEGACY_OBJECT_TYPES` - legacy object types that hybrid mode blanks instead of deleting; GEMS components replacing them get the `_gems` suffix
- `TIMESERIES_NAME_TO_METHOD` - maps template timeseries keys → antares-craft getter methods
- `OTHER_SERIES_FIELDS`, `SCENARIO_SERIES_FIELDS`, `COLUMN_REQUIRED_FIELDS` - which `object-properties` fields are series, which have one series per scenario, which are matrices of distinct quantities (see "Declared dependencies")
- `ENTRY_FILTER_KEYS` - the keys an `include`/`exclude` entry's `filter` can set, by entry type: properties and series of the object, `hydro` properties and series, `value` for a matrix
- `STUDY_ENTRY_TYPE`, `STUDY_SETTING_KEYS`, `STUDY_SETTING_ENUMS` - the `study` entry type of an `exclude`, the study settings its `filter` can set (antares-craft `OptimizationParameters` and `AdvancedParameters` fields), and those that are enums (values checked at load)
- `AREA_DATA_TYPES` - the area datum entry types (`hydro`, `load`, `solar`, `wind`, `misc_gen`)
      utils.py - small I/O helpers
- `resolve_path` - resolves a `Path` to absolute, raises if it doesn't exist
- `check_file_exists` - returns `True` only if file exists and is non-empty
- `dump_to_yaml` - serializes a Pydantic model into `system.yml` (`mode="json"` + `yaml.safe_dump`: plain YAML only, unset and `None` fields omitted)
- `save_to_file` - writes a DataFrame/Series to a tab-separated file, creating dirs as needed

      logger.py - loger factory 
- Logger(name, file_name) - creates a logging.Logger that writes to both stdout and an optional .log file at INFO/DEBUG level with timestamp + module + line format

      data_preprocessing/
        preprocessing.py - `ModelConversionPreprocessor`: extracts raw data from the study and converts it to GEMS parameter values

- `convert_param_value(id, value_content, component_id, time_dependent, scenario_dependent)` - entry point: returns a constant directly, an external-data cell, or delegates to `calculate_value()`
- `calculate_value(obj, component_id, time_dependent, scenario_dependent)` - the two flags give the expected shape of an external series; dispatches by object type: area, matrix (load/wind/solar/misc_gen), binding constraint, link, cluster, or hydro; builds the output `.tsv` path as `{param_id}_{component_id}.tsv`
- Each `calculate_*` method fetches the relevant timeseries/scalar from antares-craft; `calculate_value()` applies the `Operation`, if any, to a series or a scalar, and records each numeric scalar so that a later parameter can use it as an operand
- External data (`[study] external_data_folder`): each file is read once (`_read_external`); series files go through the same path as study series (`_raw_value`), table cells are returned inline (`_cell_value`); a bad file, key, column, value, missing value or shape raises a `ValueError`
- Timeseries are saved to `output/input/data-series/` as `.tsv`, scalars are returned directly; a single series (the `column` read, or a matrix of one column) that is constant is returned as a scalar, and the converter then writes the parameter time- and scenario-independent

        data_classes.py        # ConversionMode enum (FULL, HYBRID)
    data/
      config.ini               # Default INI config template
      model_configuration/     # Built-in YAML conversion templates, found by their `name`
        antares_historic/      # Equivalents of the Antares objects, converted by default
        reference_models/      # Models of libs/reference_models (battery, st_storage_mccormick, renewable curtailment, generation constraints), converted only if listed
  libs/
    antares_historic/
      antares_legacy_models.yml   # GEMS model definitions for Antares legacy components
    reference_models/
      andromede_v1_models.yml     # Andromede reference models (battery, DSR, curtailment, generation constraints, etc.); depends on antares_legacy_models
  catalogs/                       # GEMS-ViewsBuilder metric catalogs
  taxonomies/                     # Taxonomy + flattened copy (temporary, no parent categories)
  views_config/                   # GEMS-ViewsBuilder view templates (extra-locations, aggregations-patterns filled per study; metrics lists every metric of the template's catalog, as <catalog_id>.<metric_id>, to trim per study)
    view_config_digest_*.yml      # mirror the legacy digest (mc-all/grid/digest.txt): one year_all pattern, no location-filter, area: every catalog metric, those that differ from the digest commented in the area catalog; link: FLOW_LIN only; extra-locations (districts) filled per study
  antares_runner/
    antares_runner.py             # AntaresHybridRunner, benchmarker, modeler runner
tests/
  input_converter/               # Unit/integration tests (in-memory studies via antares-craft)
  antares_historic/              # E2E tests (require Antares Simulator binary)
  library_models/                # E2E tests of library models without template; gems_study.py writes GEMS studies
  antares_runner/                # Unit tests of antares_runner (simulation table reading)
  consistency/                   # Libraries, catalogs, taxonomies and view configs: consistency and GEMS-ViewsBuilder compatibility (no binary needed)
docs/
  scenario-groups.md             # User guide: how components get their scenario group
.github/workflows/ci.yml        # CI pipeline
.github/workflows/check-views-builder-update.yml  # Weekly check: opens an issue on new GEMS-ViewsBuilder release
pyproject.toml                   # Package metadata, tool config (Black, isort, mypy)
dependencies.json                # Antares Simulator version for CI
```

---

## Conversion Pipeline

### Overview

1. **CLI** (`main.py`) reads an INI config specifying study path, output folder, library paths, conversion mode and, optionally, the models to convert (`model_list`) and a user template folder (`template_folder`). A non-empty `model_list` in the former `[hybrid]` section aborts the conversion: it would otherwise convert every template.
2. **AntaresStudyConverter** (`converter.py`) loads the Antares study via `antares-craft`, loads YAML conversion templates, and iterates through each model type.
3. **Template loop** (`templates.py`, `parsing.py`): each template is instantiated for each link, area or cluster it applies to, the placeholders its parameter declares (`${area}`, `${thermal}`, `${link}`, etc.) replaced with the object IDs (see below).
4. **Data extraction** (`preprocessing.py`) reads timeseries and scalar parameters from the study, writes timeseries to TSV files in `data-series/`.
5. **Output**: a GEMS `InputSystem` dumped to `input/system.yml`, with libraries copied to `model-libraries/` and timeseries in `data-series/`.

### Workflow of `process_all()`

The nested part is the template loop (see below).

```mermaid
flowchart TD
    init["<b>AntaresStudyConverter()</b><br/>reads the user modeler-scenariobuilder.dat, if given:<br/>unreadable: warning, as without it<br/>malformed line, series below 1, MC year out of the study<br/>or set twice, or group missing MC years: ValueError"]
    select["<b>_select_templates()</b>, in the constructor, before copying the study<br/>YAML to ConversionTemplate, those of models_to_convert<br/>rejected at load: not exactly one template parameter,<br/>unknown parameter type,<br/>ill-formed placeholder declaration, undeclared placeholder,<br/>study entry in include or a term parameter, or with an unknown value,<br/>ill-formed terms,<br/>model not of the form library.model,<br/>include or exclude entry ill-formed or that can never match,<br/>empty include,<br/>value without exactly one source, negative column,<br/>column or type: max with an external-data cell, cell on a time- or scenario-dependent parameter,<br/>property external-data without cell, cell of a file other than .csv, ${link} in an external-data file,<br/>scenario-dependent parameters without scenario-group, or scenario-group without them,<br/>dependencies not matching the value read (see Declared dependencies),<br/>matrix of distinct quantities without column,<br/>parameter operand not a scalar declared before"]
    setup["<b>Setup</b><br/>copy the libs to model-libraries/<br/>create data-series/"]
    check["<b>check_templates()</b><br/>the selected templates, against the lib files and the study<br/>short-term storage converted without its constraints: ValueError"]

    subgraph perTemplate["For each template: apply_conversion_template() gives a SystemFragment"]
        direction TB
        subgraph perObject["For each study object (area, link or cluster, per for_each)"]
            direction TB
            objs["<b>study_objects()</b><br/>none if the study settings match a study entry of its exclude,<br/>keeps the objects matching the template's include, if any,<br/>skips its exclusions and the disabled clusters"]
            inst["<b>instantiate()</b><br/>all placeholders in one pass<br/>gives a TemplateInstance"]
            subgraph conv["_convert_instance()"]
                direction TB
                comps["components + .tsv series<br/><b>_scenario_group()</b> per component<br/>(docs/scenario-groups.md): no group covering<br/>every MC year, unless only single series: ValueError"]
                full["<b>Full mode</b><br/>port connections marked full"]
                hybrid["<b>Hybrid mode</b><br/>area connections and port connections<br/>marked hybrid<br/>+ legacy objects to delete"]
                comps --> full
                comps --> hybrid
            end
            objs --> inst --> comps
        end
        err["KeyError or FileNotFoundError:<br/>logged, the template's conversion stops at that object"]
        perObject -.-> err
    end

    merge["<b>Merge the fragments</b><br/>duplicate component ids, or a scenario group<br/>with different entries across templates: ValueError<br/>SystemSchema (full) or HybridSystemSchema (hybrid)<br/>+ scenario groups + legacy objects"]
    connections["<b>_check_connections()</b><br/>connection or area connection to a component<br/>missing from the system: ValueError"]
    out["<b>Output</b><br/>modeler-scenariobuilder.dat: user file lines + generated groups, if any<br/>delete_legacy_objects(), hybrid only<br/>input/system.yml<br/>optim-config.yml, unless one exists"]

    select --> init --> setup --> check --> perTemplate --> merge --> connections --> out
```

The template loop and the merge run in `system_and_scenario_groups()`, which `process_all()` calls with the templates from `check_templates()`.

### Template loop

| Term | Class | Meaning |
|---|---|---|
| template | `ConversionTemplate` | the YAML file, with placeholders; shares its body (`TemplateBody`: model, components, connections, legacy objects to delete) with its instances |
| object kind | `ObjectKind` | what a template is instantiated for: `ConversionTemplate.for_each` |
| study object | `StudyObject` | one link, area or cluster of the study; gives the values of the placeholders |
| instance | `TemplateInstance` | the template instantiated for one study object, no placeholder left |
| fragment | `SystemFragment` | the GEMS output of one or more instances |

`apply_conversion_template()` loops over `study_objects(template, …)`, instantiates the template for each (`template.instantiate(study_object.substitutions(template.parameter))`) and converts the instance (`_convert_instance()`). Each component that declares a `scenario-group` gets it from `_scenario_group()`: from the user's modeler-scenariobuilder.dat; else, once the legacy SB entries of the legacy objects its scenario-dependent parameters read are read (`legacy_sb_sources()`), no group if each of these parameters reads a single series, or the group takes the entries of the objects read with several series; anything else raises a `ValueError`. [docs/scenario-groups.md](docs/scenario-groups.md) is the reference for these rules: update its flowchart with the code, rather than restating it here. Duplicate component ids in the merged system raise a `ValueError` (e.g. links `a / b_c` and `a_b / c` both give `a_b_c_link`).

- **`for_each`** is the `type` of the single template parameter: `link`, `area`, a cluster type (`thermal`, `renewable`, `st_storage`: the clusters of that type in each area), `st_storage_constraint` (see below), or `binding_constraint`. The `generation_constraint_*` templates of `reference_models/` convert binding constraints on thermal clusters, each keeping the constraints its model fits with e.g. `include: [{type: binding_constraint, filter: {time_step: hourly, operator: less}}]`; for other constraints, the user provides the template and the model.
- **`placeholders`** (under the template parameter) declares the placeholders the template uses, `<attribute>: <placeholder>`: `area` for an area, `area` and `cluster` for a cluster, `link` for a link, `binding_constraint` for a binding constraint, `area`, `cluster` (the storage) and `storage_constraint` for a short-term storage constraint (`PLACEHOLDER_ATTRIBUTES`). `link: ${link}` also gives the areas of the link, `${link.area_from_id}` and `${link.area_to_id}`; `storage_constraint: ${constraint}` also gives the id of the constraint without the occurrence, `${constraint.id}` (`DERIVED_PLACEHOLDERS`). The names are free (`${name}`, letters, digits and `_`), but the reference templates use `${area}`, `${link}` and the cluster type (`${thermal}`). `TemplateParameter.placeholder_attributes()` gives `{placeholder: attribute}`, the only source for the rest of the code. An unknown attribute, an ill-formed placeholder, or one declared for two attributes is rejected at load.
- **Terms of a binding constraint:** a `binding_constraint` parameter may have `terms`, a list of parameters that create no instance. Each has the form of a template parameter, without `terms`: its `type` (`thermal` or `link`) gives the terms of the constraint it lists, its own `include` / `exclude` filter them, and its `placeholders` stand for one term. Each item of `components`, `connections` or `area-connections` holding one of these placeholders is repeated for each of these terms (`instantiate(substitutions, term_substitutions)`). Several lists may have the same type (e.g. two groups of clusters connected to two ports), with different placeholders. Rejected at load: these placeholders anywhere else, those of two lists in one item, a placeholder declared by two lists or by a list and the constraint, or an empty `terms`. A term parameter selects its objects like a template parameter (`templates._select()`: `include`, `exclude`, disabled clusters skipped), among the active terms of non-zero weight of the constraint; the other terms are not converted (e.g. terms the template replaces by a parameter, such as a coefficient read as a term weight). Weights and offsets are not checked: a connected term must have the weight the model gives it, the user's responsibility. As in Antares, the terms on disabled or must-run clusters are ignored (`templates._active_terms()`), and a constraint without active term is skipped with a warning (in hybrid mode, it stays in the study). Disabled binding constraints are skipped like disabled clusters; their scenario builder entries are those of their group. An area in `legacy-objects-to-delete` must be listed by one instance only: a second deletion only logs a warning.
- **Additional constraints of short-term storages** (`st_storage_constraint`): one instance per occurrence of each constraint. `${constraint}` is `<constraint id>_<index of the occurrence, from 0>`, for the component id and the field `is_hour_constrained`; `${constraint.id}` is the constraint id, for every other field and for the scenario group, which the occurrences share. An `include` / `exclude` entry takes the constraint id and matches all its occurrences: in its `storage-constraint`, use `${constraint.id}`, not `${constraint}` (an occurrence id, which matches nothing). Each occurrence sums over its own hours of the week, so each gives one component, connected to the storage (`storage_port`). The three templates `st_storage_constraint_less`, `_greater` and `_equal` split the constraints by operator with `exclude` entries, like `thermal` and `thermal_must_run`. Disabled constraints, and those of disabled storages, are skipped. Fields: `hourly_bound` (the right-hand side, 0 without a file), `is_hour_constrained` (1 at the hours of the occurrence, every week), `injection_weight` and `withdrawal_weight` (from the `variable`; the efficiencies of the storage for `netting`). `is_hour_constrained` is shifted to the first simulated day (`simulation.start`), where the weeks start: GEMS series are read at the hour of the year. A study converted in full mode must therefore be run from that day. A storage converted without its enabled constraints raises a `ValueError` in both modes, in `check_templates()`, before anything is converted: they would be lost (antares-craft deletes them with the storage).
- **Substitution** replaces the placeholders in every string of the template body (values, not keys), in one pass. A placeholder not declared (`${aera}`) is rejected at load, so `instantiate()` only asserts that none is left.
- **`include` and `exclude`** (under the template parameter) take the same entries, matched by `templates.matches()`. An entry sets `type` (an `ObjectKind`, or an area datum: `load`, `solar`, `wind`, `misc_gen`, `hydro`) and at least one of the fields of its type, nothing else: `area` for an area, `link` for a link, `area` and `cluster` for a cluster type, `binding-constraint-id` for a binding constraint, `area`, `cluster` and `storage-constraint` for a short-term storage constraint, `area` and `column` for a matrix, and `filter` for all. It matches the objects with each value it gives (`{type: thermal, cluster: c}`: the clusters `c` of every area). These ids can be fnmatch patterns (`cluster: "*_batteries_inj"`). They can use the placeholders declared by the parameter of the entry, which stand for the object examined: `cluster: "${area}_batteries_inj"` matches `fr_batteries_inj` in `fr` but not in `de`, unlike the pattern. A placeholder in a `filter` is rejected at load. An area entry also matches its clusters and the links it is an end of.
- **`filter`** (in an entry): the entry matches only the objects with these values, read on the antares-craft object (`ENTRY_FILTER_KEYS` in `config.py`): a property (`{group: nuclear}`), a series named as a parameter `field` (`{thermal_series: null}`). An area datum entry filters the areas on their data, and requires `filter`: `{type: hydro, filter: {ror: null}}` (a `Hydro` property or series), `{type: load, filter: {value: null}}` (`value`: the matrix, or its `column`). A series key only takes `null`, which a series empty or all zeros matches; a property key takes a value, never `null`: enums are compared by value, strings case-insensitively. The keys of a `filter` all apply (AND); the entries of an `include` or `exclude`, any of them (OR). An unknown key, or an empty `filter`, is rejected at load. `filter` reads the objects the template is instantiated for, not their area: only an entry of the template's `for_each` type can set it (an area or area datum entry with `filter` only in an area template). Ids are the antares-craft ones: links are `<area 1> / <area 2>` with the areas in alphabetical order (`de / fr`, not `fr / de`).
- **Study entries** (`{type: study, filter: {<setting>: <value>}}`, in the `exclude` of the template parameter only): study settings read with `study.get_settings()` (`STUDY_SETTING_KEYS`: the optimization and advanced parameters). If the study has every value of one of them, the template is instantiated for no object (logged at info level) and its `include` is not checked against the study. Values are compared as in `filter`; an entry with an id, an empty or unknown key, or a value that is not one of the enum's is rejected at load, and so is a study entry in an `include` (its entries are alternatives: the others would be kept in any study) or in a term parameter. The thermal templates use them to split the clusters by unit-commitment mode: `thermal_accurate`, `thermal_milp` and `thermal_fast` (the models of the same names) each exclude the two other modes (`{unit_commitment_mode: <mode>}`), so by default exactly one of them applies to a study. A new mode must be excluded in each of them (`test_thermal_template_of_the_unit_commitment_mode` fails otherwise).
- **Selection:** `study_objects()` keeps the objects matching an `include` entry, minus those matching an `exclude` entry, minus the disabled clusters. Both keys only apply to their own template. Without `include`, every object the template iterates over is kept, as in the reference templates, which declare none. An empty `include` (`[]`, or `include:` with its entries commented out) is rejected at load, so that commenting out all its entries cannot silently convert every object.
- **Checked at load** (`ConversionTemplate._check_entries()`): an entry must be able to match an object the template iterates over, so its `type` is `area` or the template's `for_each`:

  | template iterates over (`for_each`) | `type: area` | `type: link` | `type: <cluster type>` |
  |---|---|---|---|
  | areas | that area | rejected | rejected |
  | links | the links it is an end of | that link | rejected |
  | clusters of a type | its clusters of that type | rejected | that cluster, if of the template's type, else rejected |

  A short-term storage constraint template accepts `area` and `st_storage_constraint` entries (e.g. `filter: {operator: less}`).

  A binding constraint template only accepts `{type: binding_constraint, …}` entries (`binding-constraint-id` and/or `filter` on its properties, e.g. `{time_step: daily}`).

  Whatever the template iterates over, its `exclude` also accepts `{type: study, …}` entries (see "Study entries").

  Any other entry is rejected, and so is a placeholder its parameter does not declare.
- **Checked against the study** (`check_include_matches_study()`, called by `check_templates()`, before anything is converted): an `include` entry matching no object of the study, before `exclude`, is a `ValueError`, also in a term parameter (a pattern must match at least one). An unmatched `exclude` entry is allowed: it excludes nothing. An `include` entry that sets only a `filter`, with no id to misspell, only logs a warning (e.g. a study without weekly binding constraints, for a template filtering on `time_step: weekly`).
- **Empty series:** `load`, `solar`, `wind` and `ror` exclude the areas whose series is empty or all zeros (`{type: load, filter: {value: null}}`), and each `misc_gen_<technology>` template its column (`{type: misc_gen, column: n, filter: {value: null}}`; a column absent from the matrix counts as empty): no component is generated for them. Keep these entries when editing their `exclude`.
- **Must-run split:** `thermal_accurate` (and `thermal_milp`, `thermal_fast`) excludes `{type: thermal, filter: {must_run: true}}`, `thermal_must_run` `{must_run: false}`: convert both to convert every thermal cluster (`thermal*` lists the template of each unit-commitment mode, their study entries keep one). Both use `exclude`, not `include`: an `include` entry must match the study, and a user `include` keeps the split. Keep these entries when editing their `exclude`.
- **Production-factor split:** likewise, `renewable_power_generation` excludes `{type: renewable, filter: {ts_interpretation: production-factor}}` and `renewable_production_factor` `{ts_interpretation: power-generation}`; the latter multiplies the series (in [0, 1]) by `nominal_capacity` and `unit_count`. Both convert to the GEMS model `renewable`.
- **Renewable generation is not rounded:** Antares rounds it to the nearest MW, the converter keeps the exact values, so objectives differ slightly (noted in both templates). E2E tests use whole MW.
- **Objects not converted** stay legacy in hybrid mode (not converted, hence not deleted). In full mode they are absent from the system, but the other templates are not restricted with them: leaving an area out of one template leaves the components of the others connected to its missing node, and `process_all()` raises a `ValueError` listing the components missing from the system (`_check_connections()`, which also checks the area connections of hybrid mode). Restrict the templates consistently.
- **Filling `exclude` is the user's responsibility:** the reference templates only exclude what they cannot convert themselves (battery excludes the `z_batteries` areas). To keep e.g. the battery legacy artefacts from being converted by the area, thermal or link templates as well, the user declares them in the `exclude` of those templates (see `exclude_battery_artefacts` in `tests/input_converter/conftest.py`). Examples: see "`include` and `exclude` examples" below.
- **`include`/`exclude` and `legacy-objects-to-delete` are distinct**: the former decide which objects are iterated over (both modes); the latter lists what hybrid mode removes from the study copy after the conversion.

### Two Conversion Modes

`models_to_convert` (`model_list`) gives the templates to convert, by name or fnmatch pattern (`thermal*`, `misc_gen_*`): the converter adds and drops none, but warns when `area` is listed in hybrid mode, where its nodes are connected to nothing. Without it, the templates of `model_configuration/antares_historic/` are converted, except `area` in hybrid mode (the legacy areas stay in the study); those of `reference_models/` only if listed. These are alternatives to a default template (`st_storage_mccormick`, with the component ids of `st_storage`: list one of the two, not `st_storage*`, which lists both) or additions: `renewable_curtailment_power_generation` / `_production_factor` (curtailment bands of a renewable cluster, which they do not delete, sharing the scenario group of the renewable component) and `generation_constraint_<time step>_<operator>` (the binding constraints of that time step and operator, their thermal terms connected by `generation_constraint_port`; the thermal clusters must be converted too, link terms and weights are not converted). Their parameters with no legacy counterpart are constants (0: no hurdle cost or McCormick cut, no curtailment, no availability term): copy the template to a user folder to set them. A `template_folder` without `models_to_convert` is a `ValueError`: which built-in templates the user's replace is not known. A study with batteries needs `battery` listed, with the exclusions of example 6: by default, its artefacts are converted as clusters and links, which fails in hybrid mode (the binding constraints prevent their deletion) and loses these constraints in full mode.

- **FULL** — generates a standalone GEMS study from scratch. Components are connected via port-to-port connections, so an area template must be listed.
- **HYBRID** — copies the original Antares study, replaces selected components with GEMS equivalents using area-connections, and deletes the replaced legacy objects from the copy. Antares >= 10.2 gives legacy objects the same ids as the templates (e.g. `<area>_thermal_<cluster>`, `<area>_load`) and rejects GEMS components that reuse the id of a legacy object still in the study. Replaced clusters and links are deleted, so their GEMS components keep the template id. When antares-craft refuses a deletion because a binding constraint references the object, the conversion fails with a `ValueError`: the legacy object would be counted twice, and Antares would reject the GEMS id. Converting the constraint too (a user template with a `binding_constraint` parameter, deleting it) avoids it: binding constraints are deleted first. Area-level objects (load, wind, solar, misc gen, hydro, ror) cannot be deleted, only blanked: the GEMS components that replace them get the `_gems` suffix (`HYBRID_COMPONENT_ID_SUFFIX`, e.g. `fr_load_gems`). The converter adds it, not the templates, for every template whose `legacy-objects-to-delete` has a type in `BLANKED_LEGACY_OBJECT_TYPES` (`config.py`). Port connections are kept only when marked `modes: [..., hybrid]` (e.g. between two GEMS components); one to a component absent from the system (such as `${area}_node`) raises a `ValueError`. The copy goes to `output_path`; a `ValueError` is raised when it is inside the source study. With `copy_all=False`, only what antares-craft and Antares read is copied: `study.antares`, `settings/`, `input/`, `user/expansion/` (Xpansion) and the root-level `.yml` files (`_minimal_study_ignore`).

**Output folder** (both modes, `_prepare_output_folder()`): `output_path` is the converted study folder itself and must be absent or empty, otherwise a `ValueError` is raised. With `overwrite` (`[study]`, default `false`), a non-empty folder is deleted first, whatever it contains, unless it is, contains or is inside the source study, or contains a library, the external data folder or the user's modeler-scenariobuilder.dat.

### Config Registry (`config.py`)

This module is a central lookup table that maps component types to `antares-craft` API methods. All dictionaries (`TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD`, `MATRIX_TYPES_TO_SET_METHOD`, `TIMESERIES_NAME_TO_METHOD`, etc.) are authoritative — reading a new kind of legacy object requires entries here. Templates are not registered: they are found by their `name`.

---

## YAML Conversion Templates

Templates in `input_converter/data/model_configuration/` (built-in) and in the user `template_folder` define how each Antares component type maps to a GEMS model. `models_to_convert` / `model_list` names them by their `name` (e.g. `st_storage`, `lt_storage`), which must be unique: to adapt a built-in template to a study, copy it to the user folder under another name. Every template follows this structure:

```yaml
template:
  name: <model-name>                    # e.g., thermal, link, battery
  model: <library_id>.<model_id>        # GEMS model reference
  template-parameters:
    - type: <type>                      # area, link, thermal, renewable, st_storage, st_storage_constraint, binding_constraint: one instance per object
      placeholders:                     # <attribute>: <placeholder>, free names, usable below (see "Template loop")
        area: ${area}                   # area, thermal, renewable, st_storage, st_storage_constraint
        cluster: ${thermal}             # thermal, renewable, st_storage, st_storage_constraint (the storage)
        storage_constraint: ${constraint}  # st_storage_constraint: <constraint id>_<index of the occurrence>; also gives ${constraint.id}, the constraint id
        link: ${link}                   # link; also gives ${link.area_from_id} and ${link.area_to_id}
        binding_constraint: ${binding_constraint}  # binding_constraint
      terms:                            # optional, binding_constraint only: lists of its terms (see "Template loop")
        - type: thermal                 # or link; same form as a template parameter, without terms
          placeholders: ...             # the items below using them are repeated for each term
      include:                          # optional: only the objects matching an entry; without it, every object (see "Template loop")
        - { type: ..., area: ... }
      exclude:                          # optional: not the objects matching an entry, applied after include
        - { type: ..., area: ..., filter: {<key>: <value>} }  # filter optional
        - { type: study, filter: {<setting>: <value>} }  # e.g. {unit_commitment_mode: milp}: no object if the study has it

  components:
    - id: <id-with-${variable}-placeholders>
      parameters:
        - id: <param_id>
          time-dependent: true|false
          scenario-dependent: true|false
          value:
            constant: <number>            # OR object-properties reference OR external-data below
            object-properties:
              type: area|thermal|link|load|solar|wind|st_storage|st_storage_constraint|binding_constraint|hydro|misc_gen
              area: ${area}
              cluster: ${thermal}         # for cluster types
              field: <antares_craft_field>
            external-data:                # a .csv/.tsv file of [study] external_data_folder
              file: ${area}/<file>.csv    # series: header row in a .csv, none in a .tsv; rows = 8760 hours (1 if not time-dependent; any with type: max), columns = series
              cell:                       # optional: one value of a keyed .csv table (first column = key);
                key: ${area}              #   parameter neither time- nor scenario-dependent, or property
                field: <column_header>
            column: <int>                 # optional: extract specific column from matrix (not with cell)
            operation:                    # optional: transform after extraction
              type: max                   # OR multiply_by / divide_by: <value>, <param_ref> or {type, area, cluster, field} (a study scalar), or a list of these, applied in turn
      properties:                         # optional: component properties (string values)
        - id: <property_id>
          value:
            constant: <number|string>     # OR object-properties reference (same syntax as parameters); supports template variables (e.g. ${thermal})
            object-properties:
              type: area|thermal|link|...
              area: ${area}
              cluster: ${thermal}
              field: <antares_craft_field> # scalar field; result is converted to string

  connections:                # port-to-port
    - component1: ...
      port1: ...
      component2: ...
      port2: ...
      modes: [full, hybrid]     # optional, default [full]: modes the connection is kept in
  area-connections: [...]     # HYBRID mode: port-to-area
  legacy-objects-to-delete:   # HYBRID mode: objects to remove from copied study
    - type: ...               # same fields as object-properties, and column for a matrix
      area: ${area}
```

### Key template conventions

- **Placeholder syntax**: `${area}`, `${thermal}`, `${link}`, etc., declared by the template parameter — replaced for each study object the template is instantiated for. In YAML, `${…}` is only valid unquoted in block style, not in `{…}`; a pattern starting with `*` must be quoted. Both mistakes fail at load.
- **Link attribute access**: `${link.area_from_id}`, `${link.area_to_id}` are replaced by the link's areas (`${link.area_from_id}_node` → `at_node`). No other link attribute is allowed.
- **Binding constraint fields**: a term weight is read with the term id as `field`, with `%` and `.` separators (e.g., `${area}%z_batteries`, `${area}.${area}_batteries_inj`). `rhs` (`binding_constraint_rhs()`) gives the right-hand side of the operator, hourly; for `both`, use `rhs_less` and `rhs_greater` (upper and lower bounds; `equal` gives both). A field the operator has no right-hand side for raises a `ValueError`; an empty matrix gives 0. Only the 8760 first hours are kept (the matrices cover a leap year). A daily or weekly constraint gives each hour its daily value / 24: its model sums both sides over each day (`sum(24d .. 24d+23, …)`) or over the week (`sum(…)`).
- **Column indexing**: 0-based, references actual columns in Antares data matrices.
- **Operations**: an operand can be the id of a parameter of the same component declared before it, neither time- nor scenario-dependent (checked at load; e.g., `divide_by: reservoir_capacity`). An `object-properties` operand reads a scalar from the study: the thermal costs are the cluster cost times its modulation column (`multiply-by: {type: thermal, …, field: marginal_cost}` on column 0, `market_bid_cost` on column 1). A list of operands applies each in turn (`renewable_production_factor`: `multiply-by: [nominal_capacity, num_units]`).
- **External data**: files are read and rewritten (series to `data-series/`, cells inline), never copied. `${link}` (whatever its declared name) is rejected in `file` (link ids contain `" / "`): use its attributes, e.g. `${link.area_from_id}_${link.area_to_id}.csv`. It is allowed in `cell.key` (`at / fr`). A `.csv` is separated by `,`, a `.tsv` by tabs, decimals use `.`. A `.csv` has a header row, a `.tsv` has none; a table is always a `.csv`. Series copied from Antares (`.txt`, to rename to `.tsv`) or `data-series/` need no other change. Header names are non-empty, unique and not all numbers; no row has more fields than the first one, and the missing fields of a shorter row are empty values. Only an empty cell is missing: `NA` or `None` is a text. Otherwise, or if there is no row after the header, or if a value read is empty or not a finite number (decimal comma, `nan`, `inf`), a `ValueError` is raised: without a header, a decimal comma in a `.csv` series would silently give two series. `column` counts from 0 and ignores the header names. An external series has no legacy SB entry: a component with a scenario-dependent parameter reading several external columns needs its scenario group in the user `modeler-scenariobuilder.dat`, whatever else it reads (see [docs/scenario-groups.md](docs/scenario-groups.md)). The file must then have at least as many columns as the largest series number of the group (`_check_external_columns`).
- **Declared dependencies** (checked at load, `ParameterConversionConfig._check_dependencies`): a single value (`constant`, `type: max`, external-data cell, scalar field) is neither time- nor scenario-dependent; a `column` is scenario-independent; a study series is time-dependent; one with a series per scenario (`SCENARIO_SERIES_FIELDS`, load, solar, wind) read without `column` is scenario-dependent; a matrix of distinct quantities (`misc_gen`, `COLUMN_REQUIRED_FIELDS`) needs a `column`. External series are only checked when read (their shape is unknown at load).
- **Constant series**: a single series (the `column` read, or a matrix of one column) that is constant is written as a scalar, time- and scenario-independent. A matrix of one column that varies is written scenario-independent, whatever the template declares.
- **Electricity carrier assumption**: all current templates assume components belong to the electricity system (`carrier: electricity`). Multi-energy support would require revisiting this assumption in every template.
- **Identifier naming** (components, parameters, properties): `snake_case`; qualifier first (adjective before noun); `is_` prefix for booleans; units in schema metadata, not names. Component IDs start with the area: `${area}_<detail>` (e.g. `${area}_node`, `${area}_hydro_storage`) — never `<detail>_${area}`. Abbreviations whitelist: `gen` (generation), `prop` (proportional), `abs` (absolute), `alg` (algebraic), `min` (minimum), `max` (maximum), `num` (number), pollutant codes (`co2`, `nh3`, `so2`, `nox`, `pm2_5`, `pm5`, `pm10`, `nmvoc`, `op1`–`op5`). Everything else spelled out in full.

### `include` and `exclude` examples

The rules are in "Template loop" above; these examples go from simple to complex. The same entries work in `include`, which keeps the matching objects instead (example 7). Each entry sets `type` and some of the fields of `{type: area, area: …}`, `{type: link, link: …}` or `{type: thermal|renewable|st_storage, area: …, cluster: …}`, plus `filter` (examples 8 and 9). From example 2, the `placeholders` of the parameter are omitted. Ids are the ones antares-craft gives (e.g. link `at / fr`): an `exclude` entry with a wrong id is not rejected, it just excludes nothing.

1. **An area, in a template instantiated for each area** (load, wind, solar, hydro…): no GEMS load for `fr`; in hybrid mode its legacy load is not blanked and stays legacy.

   ```yaml
   template:
     name: load
     template-parameters:
       - type: area
         placeholders:
           area: ${area}
         exclude:
           - {type: area, area: fr}
   ```

2. **One link**, in the link template:

   ```yaml
       - type: link
         exclude:
           - {type: link, link: at / fr}
   ```

3. **All the links of an area**, in the link template: an area exclusion excludes every link the area is an end of.

   ```yaml
       - type: link
         exclude:
           - {type: area, area: z_batteries}
   ```

4. **One named cluster**, in a cluster template. To exclude all the clusters of an area, use `type: area` instead.

   ```yaml
   template:
     name: thermal_accurate
     template-parameters:
       - type: thermal
         exclude:
           - {type: thermal, area: fr, cluster: nuclear}
           - {type: area, area: de}
   ```

5. **The same cluster in every area**, with the placeholder declared for the area, which stands for the area of the cluster examined: this entry excludes `fr_batteries_inj` in `fr`, `de_batteries_inj` in `de`, etc. A pattern such as `"*_batteries_inj"` would also exclude `de_batteries_inj` in `fr`.

   ```yaml
         exclude:
           - {type: thermal, cluster: "${area}_batteries_inj"}
   ```

6. **Converting battery together with other models.** The battery template excludes the `z_batteries` and `z_batteries_pcomp` areas itself, but `exclude` is local: the area, link and thermal templates would also convert these battery artefacts. To prevent it, declare them in each of these templates (this is what `exclude_battery_artefacts` in `tests/input_converter/conftest.py` does; with it, the output is the same as before `exclude` became local). In the area and link templates, the two area exclusions are enough (they cover the areas and the links they are an end of):

   ```yaml
         exclude:
           - {type: area, area: z_batteries}
           - {type: area, area: z_batteries_pcomp}
   ```

   The thermal templates (`thermal_accurate`, `thermal_milp`, `thermal_fast` and `thermal_must_run`) also exclude the injection clusters, which are in the real areas:

   ```yaml
       - type: thermal
         exclude:
           - {type: area, area: z_batteries}
           - {type: area, area: z_batteries_pcomp}
           - {type: thermal, cluster: "${area}_batteries_inj"}
   ```

   In hybrid mode, the excluded objects are neither converted nor deleted: they stay legacy.

7. **`include`, then `exclude`**, in the thermal template: all the clusters of `fr` but `coal`, and only `de_ccgt` in `de`. In hybrid mode, the other clusters stay legacy.

   ```yaml
       - type: thermal
         include:
           - {type: area, area: fr}
           - {type: thermal, area: de, cluster: de_ccgt}
         exclude:
           - {type: thermal, area: fr, cluster: coal}
   ```

8. **By properties** (`filter`): the nuclear clusters of every area, those of `de` excepted, and the DC links. `filter` alone matches every object of the type; ids narrow it down.

   ```yaml
       - type: thermal
         include:
           - {type: thermal, filter: {group: nuclear}}
         exclude:
           - {type: thermal, area: de, filter: {group: nuclear}}
   ```

   ```yaml
       - type: link
         include:
           - {type: link, filter: {asset_type: dc}}
   ```

9. **By area data**: the areas whose inflows are all zero and that have no reservoir (both keys apply), and, in a `misc_gen_<technology>` template, the areas whose column is empty or all zeros.

   ```yaml
       - type: area
         exclude:
           - {type: hydro, filter: {mod_inflows: null, reservoir: false}}
           - {type: misc_gen, column: 1, filter: {value: null}}
   ```

**Rejected at load:**

```yaml
{type: area, area: fr, cluster: c}        # extra field: it would exclude the whole area fr
{type: link, link: at / fr}               # in a thermal template: can never match
{type: renewable, area: fr, cluster: pv}  # in a thermal template: wrong cluster type
{type: area, area: "${aera}"}             # placeholder not declared
{type: area}                              # no field but type: it would match every area
{type: thermal, filter: {mustrun: true}}  # not a ThermalClusterProperties field
{type: load, area: fr}                    # an area datum entry must set filter
{type: hydro, filter: {ror: 0}}           # a series key only takes null
{type: thermal, filter: {group: null}}    # a property key takes a value
{type: thermal, filter: {}}               # empty filter: it would match every cluster
{type: thermal, filter: {group: "${area}"}}  # placeholders are only replaced in the ids
{type: study, filter: {unit_commitment_mode: fast}}  # in an include: only in exclude
{type: area, filter: {adequacy_patch_mode: inside}}  # in a thermal template: area properties do not filter clusters
```

---

## GEMS Model Libraries

- **`antares_legacy_models.yml`** — Defines models for: `area`, `load`, `link`, `renewable`, `thermal_accurate`, `thermal_must_run`, `thermal_milp`, `thermal_fast`, `short_term_storage`, `short_term_storage_constraint_less` / `_greater` / `_equal`, `miscellaneous_generation`, `long_term_storage`. These mirror the implicit models in the Antares solver (`thermal_accurate`, `thermal_milp` and `thermal_fast`: the accurate, MILP and fast unit-commitment modes, with the same parameters, converted by the templates of the same names after the mode of the study). Its port types: `flow`, `storage`, and `generation_constraint` (`generation_constraint_port` of the thermal clusters: `generation`, their `generation_power`, and `availability`, their `cluster_max_generation`).
- **`andromede_v1_models.yml`** — Defines models for: `battery`, `dsr`, `electrolyser`, `short_term_storage_mccormick` (the legacy `short_term_storage`, plus a hurdle cost and McCormick cuts against simultaneous injection and withdrawal; daily cycle limits are additional constraints of the storage), `renewable_curtailment` and `renewable_curtailment_bands` (curtailment of an `available_power`; the bands are in taxonomy category `renewable_curtailment`, extra outputs `curtailed_power` and `minus_curtailed_power`, which the catalogs add to the cluster generation for the actual generation), `generation_constraint_hourly_less` / `_hourly_greater` / `_daily_less` / `_weekly_less` / `_weekly_greater` (generation of the clusters connected to `generation_constraint_port`, their `generation_constraint_port`, against `right_hand_side + availability_coefficient *` their availability). These represent new modelling constructs not in the legacy solver; `dsr`, `electrolyser` and `renewable_curtailment` have no template. It uses the `flow` and `generation_constraint` port types of `antares_legacy_models`: always load both (Antares 10.2.1 does not read a library `dependencies` key). `tests/library_models/test_library_models.py` solves small studies with some of these models.
- **`antares_legacy_investment_candidates.yml`** — Defines `continuous_investment_candidate` and `discrete_investment_candidate`: investment on Antares legacy thermal clusters, HYBRID mode only, solved with Antares Xpansion. No conversion template uses it yet.

The `flow` port-type of `antares_legacy_models.yml` is used for power balance connections. Its `area-connection` (HYBRID mode) maps the `flow`, `spillage_bound` and `unsupplied_energy_bound` fields to the balance, the bound on spilled energy and the bound on unsupplied energy of the legacy area, after the legacy constraints. Antares fails when a model connected to an area does not define all three (define `0` when a model does not contribute).

The investment candidates instead use a `capacity_port`, connected to a legacy thermal cluster through `thermal-capacity-connections`. Its capacity **replaces** the cluster's availability, so `existing_capacity` must carry the cluster's installed capacity, and the cluster's nominal capacity must cover the existing capacity plus the largest investment (it still bounds generation in accurate unit commitment). Their investment variables are scenario-independent: a study using them needs `resolution-mode: benders-decomposition` in `optim-config.yml`, even when only `antares-solver` runs it, and a MIP-capable solver (e.g. `highs`, not `sirius`) for the discrete model. The Xpansion E2E test is opt-in (set `ANTARES_XPANSION_DIR`), so it does not run in CI.

---

## Running Tests

### Prerequisites

- Python >= 3.11 (CI uses 3.12)
- E2E tests in `tests/antares_historic/` require the Antares Simulator binary (version defined in `dependencies.json`). They read its `bin` folder from the `ANTARES_BIN_DIR` environment variable and fail, rather than skip, when it is unset or the folder does not hold `antares-solver`. CI downloads the binary and sets the variable. Locally, e.g.:

```bash
export ANTARES_BIN_DIR=/path/to/antares-<version>-Ubuntu-22.04/bin
```

### Commands

```bash
uv sync --group dev

# Run all tests
uv run pytest

# Run tests in parallel (pytest-xdist)
uv run pytest -n auto

# Prefer parallel for unit/integration tests
uv run pytest tests/input_converter/ -n auto

# Consistency of libraries, catalogs, taxonomies and view configs (seconds, no binary)
uv run pytest tests/consistency/

# Run a specific test
uv run pytest tests/input_converter/test_converter.py::TestConverter::test_convert_thermals_to_component

# Run one test file
uv run pytest tests/antares_historic/test_thermal_model.py

# Type checking
uv run mypy src/

# Formatting check
uv run black --check --diff src/

# Coverage
uv run pytest --cov=antares_gems_converter --cov=antares_runner --cov-report=html
```

### Test Architecture

| Directory | What it tests | Dependencies |
|-----------|---------------|--------------|
| `tests/input_converter/` | Converter logic: template loop, YAML output, component generation | `antares-craft` in-memory studies (no binary needed) |
| `tests/antares_historic/` | Converted models produce correct optimization results | Antares Simulator binary |
| `tests/library_models/` | Studies with library models on their own, without template (GEMS studies written by `gems_study.py`, solved with `antares-modeler`) | Antares Simulator binary |
| `tests/antares_runner/` | `antares_runner` helpers (reading simulation tables) | none |
| `tests/consistency/` | Libraries, catalogs, taxonomies and view configs are consistent and work with GEMS-ViewsBuilder, on every such YAML file (see rule 12) | `gemspy`, `gems-views-builder` (no binary needed) |

**Fixture pattern** (`tests/input_converter/conftest.py`): Fixtures build up progressively — `local_study` → `local_study_w_areas` → `local_study_w_thermal` etc. Each adds one layer of study objects. Tests use these to create `AntaresStudyConverter` instances.

**E2E test pattern** (`tests/antares_historic/`): Create an Antares study programmatically, convert it to GEMS format, run both original and converted through the solver, compare objective values with `pytest.approx()`.

---

## CI Pipeline (`.github/workflows/ci.yml`)

Runs on every push to any branch:

1. Install deps (`uv sync --group dev`)
2. Type checking: `mypy src/`
3. Format checking: `black --check --diff` (Black 23.7.x)
4. Consistency checks: `pytest tests/consistency` (fails fast, before the Antares download)
5. Download and extract Antares Simulator binary (version from `dependencies.json`), and export its `bin` folder as `ANTARES_BIN_DIR`
6. Run the other tests (`--ignore=tests/consistency`)
7. Upload test failure artifacts on failure (logs)

The steps live in the reusable `run-tests.yml`, also used by the weekly dependency-update workflows (code quality steps excepted). When `check-antares-update` passes `antares_version`, `run-tests.yml` downloads that version instead; the tests use it through `ANTARES_BIN_DIR`.

---

## Git & Branching Model

- **`main`** — stable releases
- Feature branches from `main`, PRs back to `main`
- No direct pushes to `main`
- CI runs on every push

> **Full ecosystem developer guide:** the authoritative branching, versioning, CI/CD, and release process for all repositories (including this converter) lives in the GEMS Developer Guidelines, published at <https://gems-energy.readthedocs.io/en/latest/support/dev-guidelines/>. Fetch this page (e.g. via WebFetch) before any branching, versioning, or release work.

---

## Coding Conventions

### Python

- Type hints required; `pathlib.Path` for file paths
- Pydantic `BaseModel` for data structures (with `_to_kebab` alias generator for YAML key mapping)
- Logging via `logging.getLogger(__name__)` — no bare `print()`
- Black formatter (line-length 88), isort with Black profile
- mypy enforced on `src/` only (`ignore_missing_imports = true`)
- `pythonpath = src` in `pytest.ini` — imports use `antares_gems_converter.*`

### YAML

- Conversion template files use kebab-case keys: `template-parameters`, `legacy-objects-to-delete`, `object-properties`
- Library model IDs: lowercase with underscores or hyphens
- Indentation: 2 spaces

---

## Critical Rules for AI Agents

1. **Template ↔ model parameter and property ids must match, both ways.** Each component of a conversion template declares exactly the parameters and properties of the referenced GEMS model: no unknown id, none missing. `check_converted_models_are_in_libs` (`checks.py`) checks this for the templates in `models_to_convert` and raises a `ValueError` naming the template, component, model and ids. `test_templates_match_library_models` runs it on all templates.

2. **`config.py` is the single source of truth for mappings.** A new built-in template is a `.yml` file in one of the two folders of `model_configuration/`, found by its `name`; reading a new kind of legacy object may require entries in `TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD`, `TIMESERIES_NAME_TO_METHOD`, and other mapping dictionaries. Missing entries cause `KeyError` at runtime. Except for the default models (no `area` in hybrid mode), the converter does not branch on a template `name` (the thermal templates are told apart by their `{type: study}` exclude entries; `RENAMED_TEMPLATES` names the new names of a renamed template, e.g. `thermal` → `thermal_accurate`, `thermal_milp`, `thermal_fast`): what it does depends on the data the template reads (legacy SB source) or deletes (`BLANKED_LEGACY_OBJECT_TYPES`).

3. **Library YAML files are shared across studies.** `libs/antares_historic/antares_legacy_models.yml` and `libs/reference_models/andromede_v1_models.yml` (which depends on the former) are referenced by all conversion templates. Edits to model parameters, port definitions, or constraints affect every conversion.

4. **FULL vs HYBRID mode produce different outputs.** FULL mode uses `connections` (port-to-port). HYBRID mode uses `area-connections`, `legacy-objects-to-delete` and the `connections` whose `modes` include `hybrid` (default `[full]`: connections to `${area}_node` must stay full-only). Both sections must be kept consistent in templates.

5. **Exclusions are local to their template** (see "Template loop"). Do not add study-specific exclusions, or study-specific templates, to the reference templates: they belong in a user `template_folder`.

6. **Empty series are excluded by the templates** (see "Empty series" in "Template loop"): do not remove these `exclude` entries. In hybrid mode a `misc_gen_<technology>` template blanks only its `column`.

7. **Link ids in component ids.** The `" / "` of link ids (e.g. `at / fr`) is replaced with `_` in component ids (`_output_component_id`) and scenario groups, not in templates.

8. **Floating-point comparisons.** Always use `pytest.approx()` in tests. E2E tests use relative tolerance (`rel=0.01`) to account for LP relaxation vs MIP differences.

9. **Do not commit** `venv/`, `site/`, extracted Antares binaries, or `.pyc` files.

10. **Version tracking.** The Antares Simulator version is tracked in `dependencies.json`. When updating, also check the CI workflow for hardcoded version references; the tests take the binary from `ANTARES_BIN_DIR`, not from the version. Likewise, the `gems-views-builder` pin in `pyproject.toml` is the GEMS-ViewsBuilder version the catalogs and view configs are validated against; when the `check-views-builder-update` workflow opens an issue, re-check them, then update the pin (and `uv lock`).

11. **`system.yml` must stay loadable by GemsPy.** GemsPy reads it with `yaml.safe_load`, so it must contain plain YAML only (no `!!python` tags): keep `mode="json"` and `yaml.safe_dump` in `dump_to_yaml`. Schema defaults the converter does not set (e.g. `integer-strategy`) must stay unset so `exclude_unset` omits them: any `model_dump` → schema round-trip must use `exclude_unset=True`. `test_dumped_system_yaml_has_no_python_tags` guards this.

12. **YAML artifacts are discovered by their root key.** The consistency tests (`tests/consistency/`) run on every YAML file under `src/antares_gems_converter/`, classified by its single root key (`library`, `catalog`, `taxonomy`, `view`, `template`) in `tests/consistency/yaml_artifacts.py`. A new library, catalog, taxonomy or view config is therefore checked without touching the tests, provided it is a `.yml` file stored under the directory of its kind (`libs/`, `catalogs/`, `taxonomies/`, `views_config/`, subdirectories allowed); `test_yaml_artifacts.py` fails on an unrecognised YAML file or a misplaced one. The flattened copy of a taxonomy `<name>.yml` is `<name>_flattened.yml`, with the same id; when it exists, the view builder is given it instead of the main one.

13. **No random draw of legacy time series.** A `None` legacy SB entry means Antares draws the series at random, which GEMS cannot reproduce, and GemsPy maps MC year *k* to column *k* of a component without group. So a component with scenario-dependent parameters declares a `scenario-group` (checked at load). A parameter reading a single series is written scenario-independent; if any reads several, the entries of the group must cover every MC year, otherwise the conversion stops with a `ValueError`. Never fill missing MC years. See [docs/scenario-groups.md](docs/scenario-groups.md).

14. **Disabled clusters are skipped.** A thermal, renewable or short-term storage cluster with `enabled = False` contributes nothing in Antares, so the converter generates no component for it and logs a warning. In HYBRID mode it is not deleted either: it stays, still disabled, in the study. This is intentional — do not remove the check.

---

## Key Dependencies

Pinned Python library versions are listed in `pyproject.toml` and `uv.lock` (see [COMPATIBILITY.md](COMPATIBILITY.md#python-library-dependencies)).

| Package | Purpose |
|---------|---------|
| `antares-craft` | Read/write Antares studies programmatically |
| `gemspy` | GEMS interpreter — top-level packages `gems_craft` (`SystemSchema`, `ComponentSchema`, etc.) and `gems_craft_hybrid` (hybrid-mode-only schemas, e.g. `AreaConnectionsSchema`, `HybridSystemSchema`) |
| `pydantic` | Data validation for conversion templates and structured data |
| `pandas` / `numpy` | Timeseries data handling and numerical operations |
| `PyYAML` | YAML parsing and generation |

---

## Related Projects

| Project | Relationship |
|---------|-------------|
| [GEMS](https://github.com/AntaresSimulatorTeam/GEMS) | Defines the target YAML modelling language |
| [Antares Simulator](https://github.com/AntaresSimulatorTeam/Antares_Simulator) | Source format; solver binary used for E2E validation |
| [GemsPy](https://github.com/AntaresSimulatorTeam/GemsPy) | Python interpreter for GEMS models |
| [PyPSA-to-GEMS-Converter](https://github.com/AntaresSimulatorTeam/PyPSA-to-GEMS-Converter) | Sibling converter for PyPSA models |
