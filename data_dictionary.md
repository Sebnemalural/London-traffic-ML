# Data Dictionary — `london_collisions_merged.csv`

111,456 rows (1 row = 1 collision), 55 columns.
Source: STATS19 (DfT), Greater London, 2020–2025.

## 1. Identifiers & location

| Column | Meaning |
|---|---|
| `collision_index` | Unique ID for the collision (primary key) |
| `collision_year` | Year the collision was recorded |
| `location_easting_osgr` / `location_northing_osgr` | Ordnance Survey National Grid coordinates (metres) |
| `longitude` / `latitude` | WGS84 coordinates — used for KDE hotspot mapping |
| `local_authority_ons_district` | ONS borough code (e.g. E09000033) — spatial join key for borough-level analysis |
| `lsoa_of_accident_location` | Lower Layer Super Output Area code — finer-grained spatial unit than borough |
| `police_force` | Police force that recorded the collision (48 = Metropolitan, 1 = City of London) |

## 2. Target / outcome

| Column | Meaning |
|---|---|
| `collision_severity` | Official severity: 1 = Fatal, 2 = Serious, 3 = Slight. **Basis for the binary KSI target** |
| `worst_casualty_severity` | Most severe casualty severity within the collision (derived) — used to validate `collision_severity`; matched 100% |
| `number_of_vehicles` / `number_of_casualties` | Official DfT counts for the collision |

## 3. Temporal domain

| Column | Meaning |
|---|---|
| `date` | Collision date |
| `day_of_week` | 1 = Sunday … 7 = Saturday |
| `time` | Time of day (HH:MM) — to be converted into hour / peak-time bands |

## 4. Road environment domain

| Column | Meaning |
|---|---|
| `first_road_class` | Classification of the road the collision occurred on (A, B, Motorway, etc.) |
| `second_road_class` | Classification of the second road, if at a junction |
| `road_type` | Single carriageway, dual carriageway, roundabout, one-way street, etc. |
| `speed_limit` | Speed limit in mph at the collision site |
| `junction_detail` | Type of junction (roundabout, T-junction, crossroads, not at junction, etc.) |
| `junction_control` | How the junction was controlled (traffic signals, give way, uncontrolled, etc.) |
| `pedestrian_crossing` | Type of pedestrian crossing facility present, if any |
| `light_conditions` | Daylight, darkness with/without street lighting |
| `weather_conditions` | Fine, raining, snowing, fog, etc. |
| `road_surface_conditions` | Dry, wet, icy, flooded, etc. |
| `special_conditions_at_site` | e.g. roadworks, defective signals |
| `carriageway_hazards` | e.g. pedestrian in carriageway, debris, previous accident |
| `urban_or_rural_area` | Urban / rural classification of the site |
| `trunk_road_flag` | Whether the road is a trunk road |

## 5. Casualty-derived features (aggregated from casualties.csv; not used as predictors)

| Column | Meaning |
|---|---|
| `n_casualties_actual` | Casualty rows found for this collision (validation check vs. `number_of_casualties`) |
| `n_pedestrian_casualties` | Count of casualties who were pedestrians |
| `n_cyclist_casualties` | Count of casualties who were cyclists |
| `n_child_casualties` | Count of casualties aged under 16 |
| `n_elderly_casualties` | Count of casualties aged 70+ |
| `n_male_casualties` / `n_female_casualties` | Count of casualties by sex |
| `mean_casualty_age` | Average age of casualties in the collision (NaN if no valid ages recorded) |
| `any_pedestrian_crossing_road` | Whether any pedestrian casualty was in the process of crossing the road |

## 6. Vehicle-derived features (aggregated from vehicles.csv)

| Column | Meaning |
|---|---|
| `n_vehicles_actual` | Vehicle rows found for this collision (validation check vs. `number_of_vehicles`) |
| `n_pedal_cycles` | Count of pedal cycles involved |
| `n_motorcycles` | Count of motorcycles involved (all engine size bands) |
| `n_cars` | Count of cars involved |
| `n_goods_vehicles` | Count of goods/van vehicles involved |
| `n_buses` | Count of buses/coaches involved |
| `n_escooters` | Count of e-scooters involved |
| `min_driver_age` / `max_driver_age` | Youngest / oldest driver age recorded (NaN if none recorded) |
| `n_male_drivers` / `n_female_drivers` | Count of drivers by sex |

## 7. Behavioural domain (from vehicles.csv / casualties.csv)

| Column | Meaning |
|---|---|
| `any_skidding_overturning` | Whether any vehicle skidded, jack-knifed, or overturned |
| `main_vehicle_manoeuvre` | Most common manoeuvre among vehicles involved (e.g. going ahead, turning right, reversing) |
| `any_hit_object_in_carriageway` | Whether any vehicle struck an object in the road (e.g. parked vehicle, bollard) |
| `any_hit_object_off_carriageway` | Whether any vehicle struck an object off the road (e.g. tree, lamp post) after leaving the carriageway |
| `any_vehicle_left_carriageway` | Whether any vehicle left the road surface (nearside/offside/central reservation) |

---

**Notes**
- All `-1` (missing) and `99` (unknown) codes in categorical fields have already been recoded to `NaN` in this version of the dataset — remaining cleanup (imputation / "Unknown" category encoding) is the next pipeline step.
- Full STATS19 code definitions for each categorical field (e.g. what `junction_detail = 3` means) are documented in the DfT's [Road Safety Open Data guidance](https://www.gov.uk/government/statistics/road-safety-open-data) variable lookup tables.
