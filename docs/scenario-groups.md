# Scenario groups

In GEMS, the components of a **scenario group** use the same time series column in a given Monte Carlo (MC) year. `input/data-series/modeler-scenariobuilder.dat` gives, for each group and MC year, the column to use: one line `<group>, <MC year> = <column>`, MC years counted from 0, columns from 1. GemsPy requires an entry for every MC year of a group. A template puts a component in a group with `scenario-group`, e.g. `thermal_${area}_${thermal}_group`. The ` / ` of link ids becomes `_` in group names: the group of link `at / fr` is `at_fr_ntc_group`.

The converter never reproduces a random draw of Antares: a component either gets a group whose entries cover every MC year, or reads only single series and is written scenario-independent, or the conversion stops with a `ValueError`.

## How a component gets its group

Before any conversion:

- **Templates:** a component with `scenario-dependent: true` parameters and no `scenario-group` is rejected when the template is loaded. Without a group, GemsPy would map MC year *k* to column *k*, unlike the legacy scenario builder. A `scenario-group` without `scenario-dependent: true` parameter is rejected too, and so is `scenario-dependent: true` on a parameter that reads a single value or series (a constant, a scalar field, a `column` or a `type: max`).
- **User file:** each group of the user `modeler-scenariobuilder.dat` must have exactly one entry for every MC year of the study, with integer MC years and series. A malformed line, a series below 1, an MC year out of the study, an MC year set twice, or a group missing some MC years raises a `ValueError`.

Then, for each component of each template instance:

```mermaid
flowchart TD
  F{"The template gives the component a scenario-group?"}
  F -- no --> N0["No group<br/>(it has no scenario-dependent parameter)"]
  F -- yes --> K{"Group defined in the user modeler-scenariobuilder.dat?"}
  K -- yes --> U["Group kept, entries from the user file<br/>(legacy scenario builder not read, info log)"]
  K -- no --> R["Read the legacy scenario builder entries of the legacy objects<br/>its scenario-dependent parameters read<br/>(object missing from the study: ValueError)"]
  R --> P{"Each of its scenario-dependent parameters<br/>reads a single series?"}
  P -- yes --> I["No group, parameters scenario-dependent: false<br/>(no draw, whatever the entries)"]
  P -- no --> X{"Each of those reading several series<br/>reads a legacy object with a legacy scenario builder entry?"}
  X -- "no (e.g. external series)" --> E0["ValueError: define the group in the user file"]
  X -- yes --> H{"Same entries for all these objects?"}
  H -- no --> E1["ValueError: the group is ambiguous"]
  H -- yes --> J{"MC years with an entry?"}
  J -- none --> E3["ValueError: Antares draws the series at random"]
  J -- some --> E4["ValueError: partially filled, names the missing MC years"]
  J -- all --> M{"Same entries as the components already in this group?"}
  M -- no --> E2["ValueError: different legacy scenario builder entries"]
  M -- yes --> L["Group kept, entries from the legacy scenario builder"]
```

- **The user file** is the optional `modeler_scenario_builder_file` key of the `[study]` section of the configuration file (the command line stops if the file does not exist), or the `modeler_scenario_builder_file` argument of `AntaresStudyConverter`. Use the group names as written in `system.yml`, e.g. `at_fr_ntc_group`. Without a user file, or if it cannot be read (a warning is logged), "Group defined in the user file?" always answers no. A user file is also the way to convert a component whose legacy scenario builder entries are random or partially filled.
- **The legacy scenario builder** is read once, when a group first needs it: a user file that defines every group needs none. If it cannot be read when needed, the conversion stops.
- **Legacy objects with a legacy scenario builder entry** are the thermal and renewable clusters, the load, solar, wind and hydro (ror included) of an area, the links, the binding constraints (the entries of their group), and the inflows and additional constraints of short-term storages (Antares 9.3+; an older study has no entry for them). Several fields of one object count as one object.
- **External series** (`external-data`) have no legacy scenario builder entry. A component with a scenario-dependent parameter reading several external series needs its group in the user file, even if it also reads legacy objects with entries: these never apply to external columns. An external file read with several columns, but fewer than the largest series number of the group, raises a `ValueError`.
- **An external series drawn with a legacy object.** To draw the columns of an external file together with the series of a cluster (or of the load, a link…), give your component the scenario group of that object, e.g. `scenario-group: thermal_${area}_${thermal}_group`, and define this group in the user file with the object's entries. Both components then take the user file's entries, and the legacy scenario builder is not read for this group. Column *k* of the external file is read in the same MC years as series *k* of the object, so order the columns accordingly. To get the entries, convert the study once without your template and copy the group's lines from the output `modeler-scenariobuilder.dat` into your user file, unchanged. For example, for the thermal cluster `base` of area `fr`:

  ```
  thermal_fr_base_group, 0 = 3
  thermal_fr_base_group, 1 = 1
  ```

  The user file is a copy: if the legacy scenario builder of the study changes, update it.
- **A single series** (a matrix of one column, e.g. a study with one load series) leaves nothing to draw: the parameter is written scenario-independent, even in a component with a group. If no parameter reads several series, the component gets no group, even if the legacy entries are random or partially filled, unless the user file defines it: the group is then kept.
- **Entries:** an MC year has an entry when the legacy scenario builder gives it a series number; a random year has none. The entries of a legacy object read with a single series are ignored. Components share a group only if they get the same entries, within a template or across templates.
- **Logs:** one info line per template lists the components whose group comes from the user file.

## Output file

`modeler-scenariobuilder.dat` holds the lines of the user file, as they are, then one line per MC year of each other group, sorted by group then MC year. The file is not written when there is no user file and no group.
