# Andromede V1 Models Library — Changelog

All notable changes to `andromede_v1_models.yml` are documented here. Its versioning follows
the rules of the Antares Legacy Models Library (see `COMPATIBILITY.md`).

---

## [2.0.0]

First versioned release (1.0.0 below had no `version` field).

- **Dependency** on `antares_legacy_models`: its own `flow` port type is removed, the models
  use the `flow` (fields `price`, `spillage_bound`, `unsupplied_energy_bound` and their
  `area-connection`) and `generation_constraint` port types of that library. Both are loaded together.
- **Existing models** (ids unchanged) define the bounds of their `flow` ports, like their
  counterparts in `antares_legacy_models`:
    - `battery.injection_port`: `spillage_bound` `p_withdrawal`, `unsupplied_energy_bound` 0.
    - `dsr.balance_port`: `spillage_bound` 0, `unsupplied_energy_bound` `max_load - curtailment`.
    - `electrolyser.power_port`, `hydrogen_port`: 0 and 0.
- **New model `short_term_storage_mccormick`** (taxonomy category `short_term_storage`):
  `antares_legacy_models.short_term_storage` (all its parameters, variables, ports and
  constraints), plus a `hurdle_cost` and McCormick cuts against simultaneous injection and
  withdrawal (constraint `mccormick_cut`, enabled by `is_mccormick_cut`;
  `withdrawal_at_max_injection` is 0 for the usual cut, non-zero for a Grand'Maison cut). Daily
  cycle limits are additional constraints of the storage (`short_term_storage_constraint_less`,
  connected to `storage_port`).
- **New models `renewable_curtailment` and `renewable_curtailment_bands`**: curtailment of an
  `available_power` in MW, as in `antares_legacy_models.renewable`, with a
  `non_curtailable_share` and, for the bands, a `curtailable_share_<i>` per band. Curtailing
  costs `generation_cost[_<i>]` (positive) per MWh, so the marginal price is `-generation_cost`
  when curtailing. Outputs
  `curtailed_power[_<i>]`, extra outputs `non_curtailable_power`, `non_curtailed_power`, and
  `curtailed_power`, `minus_curtailed_power` for the bands. The bands are in taxonomy category
  `renewable_curtailment`, with properties `technology` and `name` (those of the curtailed
  cluster).
- **New models `generation_constraint_<hourly|daily|weekly>_<less|greater>`** (hourly less
  and greater, daily less, weekly less and greater): the generation of the clusters connected
  to `generation_constraint_port` (to their `generation_constraint_port`) compared to
  `right_hand_side + availability_coefficient *` their availability.

## [1.0.0]

State of the library before it was versioned (it had no `version` field). Library
`andromede-v1-models`, taxonomy `antares_legacy_taxonomy`, no dependency.

- **Port type** `flow`, defined by the library, with the single field `flow`.
- **`dsr`**: curtailment of a load `max_load` at `curtailment_price`; `balance_port` defines
  `flow` only.
- **`electrolyser`**: consumes `power` (up to `p_max`) on `power_port` and produces
  `efficiency * power` on `hydrogen_port`; `flow` only.
- **`battery`**: injection, withdrawal and level bounded by the nominal capacities times their
  modulations and by the rule curves times `reservoir_capacity`; `level_equation` with the
  efficiencies, `marginal_cost` on injection, property `carrier`; `injection_port` defines
  `flow` only.
