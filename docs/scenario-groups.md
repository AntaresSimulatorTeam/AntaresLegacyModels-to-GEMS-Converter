# Scenario groups

In GEMS, the components of a **scenario group** use the same time series column in a given Monte Carlo year. `input/data-series/modeler-scenariobuilder.dat` gives, for each group and year, the column to use: one line `<group>, <year> = <column>`. A template puts a component in a group with `scenario-group`, e.g. `thermal_${area}_${thermal}_group`; the ` / ` of link ids becomes `_` in group names.

## How a component gets its group

For each component of each template instance:

```mermaid
flowchart TD
  E{"Matrix type with empty or all-zero series?"} -- yes --> S["Component skipped, no group"]
  E -- no --> F{"The template gives the component a scenario-group?"}
  F -- no --> N0["No group"]
  F -- yes --> K{"Group defined in the user modeler-scenariobuilder.dat?"}
  K -- yes --> U["Group kept, years from the user file<br/>(legacy scenario builder not read, info log)"]
  K -- no --> H{"Legacy objects with a legacy scenario builder entry<br/>read by its scenario-dependent parameters?"}
  H -- several --> E1["ValueError: the group is ambiguous"]
  H -- none --> N1["No group, warning"]
  H -- one --> J{"Any year with an explicit series?"}
  J -- no --> N1
  J -- yes --> M{"Same years as the components already in this group?"}
  M -- no --> E2["ValueError: different legacy scenario builder entries"]
  M -- yes --> L["Group kept, years from the legacy scenario builder"]
```

- **The user file** is `modeler_scenario_builder_file` of `AntaresStudyConverter`. Without one, "Group defined in the user file?" always answers no.
- **Legacy objects with a legacy scenario builder entry** are the thermal and renewable clusters, the load, solar, wind and hydro of an area, and the links. Several fields of one object count as one object.
- **Warnings:** the components left without a group get one warning per template, listing them.
- **A legacy object missing from the study** is reported like the other template errors: logged, and that template's conversion stops.

## Output file

`modeler-scenariobuilder.dat` holds the lines of the user file, if given, then the generated lines of the groups it does not define. The generated lines are the explicit years only: a random year of the legacy scenario builder is left out.
