# Choosing what a template converts: `values` and `exclude`

Each conversion template has one template parameter, which says what the template is instantiated for: each area, each link, or each cluster of one type in each area. By default, it is every such object of the study. `values` and `exclude` restrict it.

## Keys

| Key | The template is instantiated for |
|---|---|
| `name: area` | each area; placeholder `${area}` |
| `name: link` | each link; placeholders `${link}`, `${link}.area_from_id`, `${link}.area_to_id` |
| `name: area` with `cluster-type: thermal`, `renewable` or `st_storage` | each cluster of that type in each area; placeholders `${area}` and `${<type>}`, e.g. `${thermal}` |
| `values` | only the objects that match one of its entries |
| `exclude` | not the objects that match one of its entries, applied after `values` |

`values` and `exclude` take the same entries: a free `id`, which only labels the entry, and `object-properties` with exactly one of these shapes:

| `object-properties` | Matches |
|---|---|
| `{type: area, area: fr}` | the area `fr`; in a link template, the links `fr` is an end of; in a cluster template, the clusters of `fr` of the template's type |
| `{type: link, link: "de / fr"}` | that link, in a link template |
| `{type: thermal, area: fr, cluster: coal}` (or `renewable`, `st_storage`) | that cluster, in a template of that cluster type. `${area}` in `area` and `cluster` stands for the area of the cluster: `{type: thermal, area: "${area}", cluster: "${area}_ccgt"}` matches `fr_ccgt` in `fr`, `de_ccgt` in `de`, etc. |

## Rules

- An object is converted if it matches an entry of `values` (or there is no `values`) and no entry of `exclude`.
- `values` and `exclude` apply only to their own template.
- Ids are the ones antares-craft gives: lowercase, and links are `"<area 1> / <area 2>"` with the areas in alphabetical order (`"de / fr"`, not `"fr / de"`).
- **Checked when the templates are loaded:**
  - an entry of another shape, or one that can never match (e.g. a link entry in a thermal template), is rejected;
  - an empty `values` (`values: []`, or `values:` with its entries commented out) is rejected: remove the key to convert every object.
- **Checked against the study, before anything is converted:** an entry of `values` that matches no object of the study fails the conversion, with the template and the entry ids. This is checked before `exclude`, so an entry whose objects are all excluded is valid. An entry with `${area}` fails only if no area has such a cluster. An entry of `exclude` that matches nothing is not an error: it excludes nothing, so check its spelling.
- A disabled cluster is never converted, even if listed in `values`: it is skipped with a warning.
- Component ids must be unique in the converted system, otherwise the conversion fails.
- Every placeholder of a template must be one its parameter gives: `${aera}`, or `${thermal}` in a renewable template, is rejected when the templates are loaded.
- Objects not converted are handled differently in the two modes:
  - **hybrid mode**: they stay legacy, simulated as before;
  - **full mode**: they are absent from the converted system. Leaving out an area does not leave out what the other templates connect to it: their components still connect to the area's node, which is missing, and the converter does not check it. Restrict the templates consistently, e.g. exclude the area in the link, thermal, load… templates too.

## Where the templates are

The converter reads the templates from the package: `src/antares_gems_converter/input_converter/data/model_configuration/*.yaml`. To restrict what a template converts, edit its file there, in a source checkout or in the installed package; edits to an installed package are lost when it is reinstalled or upgraded. The models converted are those named in `model_list` of the converter configuration in hybrid mode, and all those of `MODEL_NAME_TO_FILE_NAME` (`src/antares_gems_converter/input_converter/src/config.py`) in full mode.

## Examples

The examples use a study with:

- areas `de`, `fr` and `it`, and links `de / fr` and `fr / it`;
- thermal clusters `nuclear_1` and `de_ccgt` in `de`; `nuclear_1`, `fr_ccgt` and `coal` in `fr`; `it_ccgt` in `it`.

Only the template parameter of `thermal.yaml` and `link.yaml` is shown.

### 1. `exclude`: everything but some objects

```yaml
template-parameters:
  - name: area
    cluster-type: thermal
    exclude:
      - id: no_fr_coal
        object-properties: {type: thermal, area: fr, cluster: coal}
      - id: no_it
        object-properties: {type: area, area: it}
```

Converted: `de/nuclear_1`, `de/de_ccgt`, `fr/nuclear_1`, `fr/fr_ccgt`. In hybrid mode, `fr/coal` and `it/it_ccgt` stay legacy.

### 2. `values` and `exclude`: a list of clusters

All the clusters of `fr` but `coal`, and only `de_ccgt` in `de`:

```yaml
template-parameters:
  - name: area
    cluster-type: thermal
    values:
      - id: all_fr
        object-properties: {type: area, area: fr}
      - id: de_ccgt
        object-properties: {type: thermal, area: de, cluster: de_ccgt}
    exclude:
      - id: no_fr_coal
        object-properties: {type: thermal, area: fr, cluster: coal}
```

Converted: `de/de_ccgt`, `fr/nuclear_1`, `fr/fr_ccgt`. In hybrid mode, `de/nuclear_1`, `fr/coal` and `it/it_ccgt` stay legacy.

With `${area}`, the CCGT of every area:

```yaml
    values:
      - id: ccgt
        object-properties: {type: thermal, area: "${area}", cluster: "${area}_ccgt"}
```

Converted: `de/de_ccgt`, `fr/fr_ccgt`, `it/it_ccgt`.

### 3. `values` on links

```yaml
template-parameters:
  - name: link
    values:
      - id: de_fr
        object-properties: {type: link, link: "de / fr"}
```

Converted: `de / fr`. In hybrid mode, `fr / it` stays legacy. With `{type: area, area: it}` instead, the links of `it` are converted: `fr / it`.
