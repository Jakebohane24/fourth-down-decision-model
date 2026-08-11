# Fourth-Down Feature Catalog

This catalog uses the production feature pipeline in `NFL_Project2_clean` as a
starting point. That project was inspected read-only and was not modified.

## Existing game-model features worth reusing

The existing model constructs current-season rolling five-game team features.
Its production configuration excludes wind. Useful transferable groups are:

- Passing and rushing EPA per play
- Overall EPA and success rate
- Passing yards per play and rushing yards per attempt
- Offensive and defensive pressure rates
- CPOE and actual completion percentage
- Pass rate and pass rate over expected
- Time to throw
- Blitz rate and defenders in the box
- Shotgun/spread and heavy-formation rates
- Offensive and defensive lineup entropy
- Points scored and allowed, touchdowns, and field goals
- Historical performance relative to the closing spread

Important naming correction: the existing feature called `home_cp`/`away_cp`
is calculated from `complete_pass`, so it is actual rolling completion
percentage. Although raw nflverse `cp` is loaded, it is not used in that
aggregation.

## Shared point-in-time rules

All model tables must include `game_id`, `play_id`, `season`, and `week` for
auditing. Every rolling feature must be calculated strictly before the play.
The first baseline will use current-season history and become eligible after
five completed games. Later experiments may add decayed prior-season priors.

Never use post-play EPA, yards gained, conversion result, final field position,
or information from later plays in the same game as predictors.

## 1. Win-probability model

### Core situational baseline

- Score differential from the possession-team perspective
- Game seconds remaining
- Half seconds remaining
- Quarter and overtime state
- Possession
- Yard line (`yardline_100`)
- Down and yards to go
- Goal-to-go indicator
- Offense and defense timeouts remaining
- Home-possession indicator
- Pregame spread from the possession-team perspective

### Team-aware challenger

Add only a compact strength representation initially:

- Pregame strength difference
- Rolling offensive EPA and success rate
- Rolling defensive EPA allowed and success rate allowed
- Starting-QB strength/availability

Later candidates include scoring strength, explosive-play strength, and
special-teams strength. Direct team identity is an experiment, not a baseline.

## 2. Go conversion model

This model estimates physical execution, not whether the coach should attempt.

### Core baseline

- Yards to go
- Yard line
- Goal-to-go
- Explicit `inches` indicator when reliably parsed
- Offense rolling EPA and success rate
- Defense rolling EPA allowed and success rate allowed
- Offense rushing EPA and yards per rush
- Defense rushing EPA and yards per rush allowed
- Offense passing EPA and CPOE
- Defense passing EPA allowed and pressure rate
- Starting-QB strength and mobility/sneak indicators

Score and clock are excluded from the first conversion baseline because they
can proxy for forced versus discretionary attempts. They will be tested only
as a documented challenger and in selection-bias sensitivity analysis.

### Stage-two conditional outcome model

- All conversion-model inputs
- Play family when specified or probabilistically integrated
- Distance to goal
- Outcome classes: failed loss/no gain, failed positive gain, short
  conversion, medium conversion, long conversion, touchdown, penalty, turnover

### Play-family extension

- QB sneak
- Other designed QB run
- Other designed run
- Dropback, including sacks and scrambles
- Team play-family tendency
- Shotgun/under-center and heavy-formation tendency

Observed play type must not be supplied to the default pre-call recommendation.
A separate play-selection model provides the mixture, or an analyst explicitly
selects an intended family for scenario analysis.

## 3. Field-goal model

- Kick distance
- Kicker identity and date-aware, partially pooled ability
- Kicker attempt volume/uncertainty
- Stadium and elevation
- Roof status
- Surface
- Temperature, precipitation, and wind only with point-in-time provenance
- Season/rule era
- Block-rate estimates

Game score and clock belong in the WP valuation of make/miss states, not in the
physical make model unless a separately evaluated pressure-effect experiment
supports them.

## 4. Punt model

### Result-type model

- Yard line
- Punter identity and partially pooled ability
- Returner/team return strength
- Coverage-team strength
- Stadium, roof, surface, and weather where reproducible
- Season/rule era

Classes include return, fair catch, downed, out of bounds, touchback, blocked,
and penalty/no-play.

### Conditional destination model

- All result-type inputs
- Result class
- Punt distance/net yards or opponent starting-yard-line distribution

Score and clock may affect punt style and are candidates for the punt outcome
model, but their selection effect must be checked.

## 5. Historical action/selection model

This model describes coaching behavior and supports selection-bias analysis. It
does not directly choose the recommended action.

- Score differential
- Game and half seconds remaining
- Yard line and yards to go
- Timeouts
- Pregame spread/team strength
- Season and postseason indicator
- Team/coach aggressiveness based only on prior decisions
- Forced-versus-discretionary indicator
- Kicker range/availability
- Weather and roof when known

Target: observed action (`go`, `field_goal`, or `punt`).

## 6. Player and availability tables

Use one versioned player-rating system rather than independent databases:

- `player_id`, position, team, season, week, and effective timestamp
- Rolling rating and sample size
- Shrunk/partially pooled rating
- Uncertainty
- Active/available status

Initial positions are quarterback, kicker, and punter. Returner and offensive
line/front-seven availability are later experiments only if historical coverage
is reproducible.

## Feature-group experiment order

1. Situational variables only
2. Add compact team strength
3. Add quarterback/kicker/punter effects to their relevant models
4. Add short-yardage-specific ratings
5. Add formation and play-family mixture
6. Add availability and weather
7. Add selection adjustment and sensitivity bounds

Each addition must be evaluated with identical game-grouped folds and locked
future-season tests. Retain it only when it improves probability scoring,
calibration, or downstream decision stability without harming important
subgroups.
