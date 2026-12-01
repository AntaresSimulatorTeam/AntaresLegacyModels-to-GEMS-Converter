# Scenario groups

In GEMS, the components of a **scenario group** use the same time series column in a given Monte Carlo year. `input/data-series/modeler-scenariobuilder.dat` gives, for each group and year, the column to use: one line `<group>, <year> = <column>`. A template puts a component in a group with `scenario-group`, e.g. `thermal_${area}_${thermal}_group`. The ` / ` of link ids becomes `_` in group names: the group of link `at / fr` is `at_fr_ntc_group`.

## How a component gets its group

For each component of each template instance:

```mermaid
flowchart TD
  E{"Load, solar, wind, misc gen or ror component<br/>with empty or all-zero series?"} -- yes --> S["Component skipped, no group"]
  E -- no --> F{"The template gives the component a scenario-group?"}
  F -- no --> N0["No group"]
  F -- yes --> K{"Group defined in the user modeler-scenariobuilder.dat?"}
  K -- yes --> U["Group kept, entries from the user file<br/>(legacy scenario builder not read, info log)"]
  K -- no --> H{"Legacy objects with a legacy scenario builder entry<br/>read by its scenario-dependent parameters?"}
  H -- several --> E1["ValueError: the group is ambiguous"]
  H -- none --> N1["No group, warning"]
  H -- one --> J{"Any year with an explicit entry?"}
  J -- no --> N1
  J -- yes --> M{"Same entries as the components already in this group?"}
  M -- no --> E2["ValueError: different legacy scenario builder entries"]
  M -- yes --> L["Group kept, entries from the legacy scenario builder"]
```

- **The user file** is the `modeler_scenario_builder_file` argument of `AntaresStudyConverter`; the command line cannot pass one. The groups it defines are the text before the first comma of its lines, blank lines and lines starting with `#` aside. Use the group name as written in `system.yml`, e.g. `at_fr_ntc_group`. Without a user file, or if it cannot be read (a warning is logged), "Group defined in the user file?" always answers no.
- **Legacy objects with a legacy scenario builder entry** are the thermal and renewable clusters, the load, solar, wind and hydro of an area, and the links. Several fields of one object count as one object.
- **An explicit entry** is a year whose legacy scenario builder entry is a series number, not random. The entries of a group are its explicit years with their series; components share a group only if these are the same.
- **Logs:** one info line per template lists the components whose group comes from the user file. One warning per template lists the components that declare a `scenario-group` but get none. If the legacy scenario builder cannot be read, a warning is logged and no component gets a group from it.
- **Errors:** a `ValueError` stops the conversion. A legacy object missing from the study is reported like the other template errors: logged, and that template's conversion stops, the others go on.

## Output file

`modeler-scenariobuilder.dat` holds the lines of the user file, as they are, then one line per explicit year of each other group, sorted by group then year: a random year of the legacy scenario builder is left out. The file is not written when there is no user file and no group.
