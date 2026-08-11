# nflverse Feature-Coverage Audit

Audit date: 2026-08-04

Source: the local `NFL_Project2_clean/data/nfl.db` play-by-play table, opened
read-only. It contains seasons 2015–2025. No files in `NFL_Project2_clean` were
modified.

## Reliability definition

A raw feature is called **reliable from year Y** when:

1. It is non-null for at least 95% of logically eligible rows in year Y.
2. It remains at least 95% in every later season through 2025.
3. A null is not being incorrectly counted when the feature is structurally
   inapplicable, such as CPOE on a rush or returner identity on a fair catch.

Features with 90–95% coverage are labeled usable with explicit missingness.
Coverage does not prove accuracy or pre-decision availability.

## Recommended availability matrix

| Feature or feature family | Eligible denominator | Reliable from | Decision |
|---|---|---:|---|
| Yards to go, yard line, goal-to-go | Fourth-down attempts | 2015 | Core |
| Score, game/half clock, quarter | Fourth-down attempts | 2015 | Core for WP/selection |
| Offense/defense timeouts | Fourth-down attempts | 2015 | Core for WP/selection |
| Possession and home/away | Fourth-down attempts | 2015 | Core |
| Pregame spread and total | Fourth-down attempts | 2015 | Core candidate |
| Rush/pass/sack/scramble indicators | Eligible scrimmage plays | 2015 | Core labels/classification |
| EPA, success, yards gained | Scrimmage plays | 2015 | Core rating inputs |
| Passer and rusher identities | Eligible pass/rush plays | 2015 | Core rating inputs |
| Run location | Rush attempts | 2015 | Candidate |
| Run gap | Rush attempts | Never (69–75%) | Exclude as required feature |
| Actual completion and CPOE/CP | True throws | 2015 (95%+) | Historical QB candidate |
| Shotgun and no-huddle | Fourth-down attempts | 2015 | Candidate |
| Offensive/defensive personnel | All scrimmage plays | 2016 | Historical tendency candidate |
| Offensive formation, team-history use | All scrimmage plays | 2016 | Historical tendency candidate |
| Offensive formation on fourth down | Fourth-down attempts | 2020 | Current-play optional feature |
| Defenders in box, team-history use | All scrimmage plays | 2016 | Historical tendency candidate |
| Defenders in box on all fourth downs | Fourth-down attempts | 2020 | Current-play optional feature |
| Defenders in box on fourth-down runs | Fourth-down rushes | 2023 | Current-play optional feature |
| Number of pass rushers | Pass plays | 2016 | Historical pressure/blitz candidate |
| `was_pressure` | Pass plays | 2023 | Reliable raw tracking feature |
| Time to throw | Pass plays | Never at 95%; ~93% from 2016 | Usable with missingness from 2016 |
| Man/zone and coverage type | Fourth-down dropbacks | 2023 | Later/analyst feature |
| Route | Fourth-down dropbacks | 2023 | Post-call model only |
| Kicker identity, distance, result | Field-goal attempts | 2015 | Core FG inputs/labels |
| Stadium, roof, surface | Field-goal attempts | 2015 | Core/candidate FG inputs |
| Temperature and wind | Outdoor games | No sustained year | Require external sourced weather |
| Punter identity and punt-result flags | Punt attempts | 2015 | Core punt inputs/labels |
| Return yards | Punt attempts | 2015 | Core punt label |
| Returner identity | Actual apparent returns | 2015 | Return-strength candidate |
| Coach identity | Fourth-down attempts | 2015 | Selection-model input |

## Observed action samples

The filtered go sample increased from 500 plays in 2015 to 928 in 2025. Annual
field-goal samples were approximately 989–1,166 attempts, and punt samples were
approximately 1,993–2,551. These are adequate league-wide samples but remain
small for unpooled player, team, or coach effects.

## Important coverage findings

### Core play-by-play

The principal game-state variables and immediate outcomes had 100% coverage in
the audited fourth-down sample for every season from 2015–2025. EPA, success,
yards, team identity, and play type also had 100% coverage across eligible
scrimmage plays. Consequently, rolling team passing/rushing EPA, success, and
yardage ratings can be constructed from 2015.

### Completion metrics

CP and CPOE appeared on 95.1–98.6% of true throws after excluding sacks and
scrambles. Their lower coverage on all dropbacks is structural. They are usable
for historical QB passing ratings beginning in 2015, with missingness handled
inside the aggregation.

### Participation and formation

Detailed personnel, formation, and box fields were absent in 2015. Across all
scrimmage plays they were approximately 99–100% complete beginning in 2016.
However, fourth-down formation and box coverage was lower in several early
seasons. Current fourth-down formation and general box count meet the sustained
95% rule only from 2020; box count specifically on fourth-down runs meets it
only from 2023.

This supports using historical team formation tendencies from 2016 while
keeping current-play formation/box inputs optional or scenario-supplied.

### Pressure and passing charting

Number of pass rushers is nearly complete from 2016. `was_pressure` and time to
throw are approximately 93% complete on general pass plays from 2016–2022.
`was_pressure` becomes complete in 2023, while time to throw remains near 93%.
Man/zone, coverage type, and route are sufficiently complete on fourth-down
dropbacks only from 2023.

Historical pressure rate can be tested from 2016 with an explicit eligible-play
denominator and missingness audit. A strict complete-case pressure feature
should start in 2023.

### Weather

Roof, surface, and stadium were complete, but temperature and wind were not.
Even after restricting to outdoor games, coverage fell to 54.0% in 2022 and
79.4% in 2023. No start year through 2025 satisfies sustained reliability.
Weather requires a separately timestamped source and historical backfill before
it can enter a production model.

### Punt destination

The `end_yard_line` field was unpopulated in the local dataset. Punt destination
must therefore be reconstructed from punt distance/return information and the
next valid possession state, with rules for touchbacks, penalties, and replayed
downs. Punt flags, punter identity, and return yards were complete from 2015.

## Rating availability versus raw-field availability

A raw field being available in 2015 does not mean a stable player/team rating is
available at the start of 2015. Point-in-time ratings require earlier attempts.
For a current-season-only Week 6 product, 2015 ratings can use Weeks 1–5, but
kickers, punters, quarterbacks, and coaches may still have very small samples.

Recommended policy:

- Use partial pooling and expose sample size/uncertainty.
- Use 2015 as the first raw-data season.
- Use 2016 as the first evaluation season when ratings need prior-season data.
- Compare this with the current-season-only Week 6 policy.
- Never treat five weeks as automatically sufficient for player-specific
  special-teams or fourth-down tendencies.

## Resulting feature eras

### Broad public baseline: 2015 onward

Use core state, EPA/success/yardage team ratings, QB passing/rushing identifiers,
FG features, punt outcomes, coach identity, stadium, roof, and surface.

### Participation-enhanced model: 2016 onward

Add historical personnel, formation, defenders-in-box tendencies, number of
pass rushers, and pressure/time-to-throw features with missingness controls.

### Tracking-rich model: 2023 onward

Add reliable current pressure, box count, coverage, man/zone, and route fields.
This era contains only three seasons, so it should be a secondary experiment,
not the sole production training set.
