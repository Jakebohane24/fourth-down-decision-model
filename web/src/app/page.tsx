"use client";

import { FormEvent, useEffect, useState } from "react";

type ActionName = "go" | "field_goal" | "punt";
type RunoffMode = "long" | "short" | "timeout" | "stopped";
type Scenario = {
  game_id: string; play_id: number; season: number; week: number; season_type: string;
  home_team: string; away_team: string; possession_team: string; defensive_team: string;
  qtr: number; ydstogo: number; yardline_100: number; game_seconds_remaining: number;
  possession_timeouts: number; defense_timeouts: number; score_differential: number;
  possession_score: number; defense_score: number;
  home_team_has_ball: boolean; possession_spread: number; pregame_total: number;
  opening_kicking_team: string; kicker_player_id: string | null; kicker_player_name: string | null;
  desc: string; actual_decision: ActionName; model_recommendation: ActionName | null;
};
type Decision = {
  recommendation: ActionName; strength: "clear" | "lean" | "toss_up";
  decision_objective: "win_probability" | "halftime_margin";
  advantage_over_next_best: number; break_even_conversion_probability: number | null;
  actions: Array<{ action: ActionName; expected_win_probability: number; expected_halftime_margin: number | null; edge_from_best: number;
    outcomes: Array<{ outcome: string; probability: number; resulting_win_probability: number }> }>;
  timeout_after_conversion_recommended: boolean;
  timeout_after_conversion_wp_gain: number | null;
};
type ScenarioPage = { total: number; limit: number; offset: number; scenarios: Scenario[]; has_more: boolean; total_is_exact: boolean };

const API = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const labels: Record<ActionName, string> = { go: "Go for it", field_goal: "Field goal", punt: "Punt" };
const teams = ["ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE","DAL","DEN","DET","GB","HOU","IND","JAX","KC","LA","LAC","LV","MIA","MIN","NE","NO","NYG","NYJ","PHI","PIT","SEA","SF","TB","TEN","WAS"];
const teamColors: Record<string, [string,string]> = {
  ARI:["#97233f","#000"],ATL:["#a71930","#000"],BAL:["#241773","#9e7c0c"],BUF:["#00338d","#c60c30"],CAR:["#0085ca","#101820"],CHI:["#0b162a","#c83803"],CIN:["#fb4f14","#000"],CLE:["#311d00","#ff3c00"],DAL:["#003594","#869397"],DEN:["#fb4f14","#002244"],DET:["#0076b6","#b0b7bc"],GB:["#203731","#ffb612"],HOU:["#03202f","#a71930"],IND:["#002c5f","#a2aaad"],JAX:["#006778","#d7a22a"],KC:["#e31837","#ffb81c"],LA:["#003594","#ffa300"],LAC:["#0080c6","#ffc20e"],LV:["#000","#a5acaf"],MIA:["#008e97","#fc4c02"],MIN:["#4f2683","#ffc62f"],NE:["#002244","#c60c30"],NO:["#d3bc8d","#101820"],NYG:["#0b2265","#a71930"],NYJ:["#125740","#fff"],PHI:["#004c54","#a5acaf"],PIT:["#101820","#ffb612"],SEA:["#002244","#69be28"],SF:["#aa0000","#b3995d"],TB:["#d50a0a","#34302b"],TEN:["#0c2340","#4b92db"],WAS:["#5a1414","#ffb612"],
};
const espnTeam: Record<string,string> = { LA:"lar", WAS:"wsh" };
function logoUrl(team: string) { return `https://a.espncdn.com/i/teamlogos/nfl/500/${espnTeam[team] ?? team.toLowerCase()}.png`; }
const outcomeLabels: Record<string, string> = {
  "failed conversion": "Failed to convert",
  "converted, no touchdown": "Converted — no touchdown",
  touchdown: "Touchdown",
  made: "Made field goal",
  missed: "Missed field goal",
  blocked_defense_nonpositive: "Blocked — recovered at or behind kick spot",
  blocked_defense_gain_1_10: "Blocked — defense returns 1–10 yards",
  blocked_defense_gain_11_20: "Blocked — defense returns 11–20 yards",
  blocked_defense_gain_21_40: "Blocked — defense returns 21–40 yards",
  blocked_defense_gain_41_plus: "Blocked — defense returns 41+ yards",
  "return touchdown": "Punt-return touchdown",
  "kicking team recovery": "Kicking team recovers",
  touchback: "Touchback",
  "receiving 1 5": "Receiving team starts at own 1–5",
  "receiving 6 10": "Receiving team starts at own 6–10",
  "receiving 11 15": "Receiving team starts at own 11–15",
  "receiving 16 20": "Receiving team starts at own 16–20",
  "receiving 21 30": "Receiving team starts at own 21–30",
  "receiving 31 40": "Receiving team starts at own 31–40",
  "receiving 41 50": "Receiving team starts at own 41–50",
  "receiving opponent half": "Receiving team crosses midfield",
};
function outcomeLabel(name: string) {
  return outcomeLabels[name] ?? name.replaceAll("_", " ");
}

function clock(seconds: number) {
  const quarterSeconds = seconds - Math.floor((seconds - 1) / 900) * 900;
  return `${Math.floor(quarterSeconds / 60)}:${String(quarterSeconds % 60).padStart(2, "0")}`;
}
function fieldPosition(s: Scenario) {
  if (s.yardline_100 === 50) return "50-yard line";
  return s.yardline_100 < 50
    ? `${s.defensive_team} ${Math.round(s.yardline_100)}`
    : `${s.possession_team} ${Math.round(100 - s.yardline_100)}`;
}
function conventionalSpread(s: Scenario) {
  const spread = -s.possession_spread;
  if (Math.abs(spread) < 0.05) return "pick’em";
  return `${s.possession_team} ${spread > 0 ? "+" : ""}${spread.toFixed(1)}`;
}
function describeMargin(value: string) {
  if (value === "") return "";
  const margin = Number(value);
  if (!Number.isFinite(margin)) return "";
  if (margin === 0) return "Tied";
  return margin > 0 ? `Winning by ${margin}` : `Losing by ${Math.abs(margin)}`;
}
function isGoalToGo(s: Pick<Scenario, "ydstogo" | "yardline_100">) {
  return s.ydstogo >= s.yardline_100;
}
function decisionPayload(s: Scenario, runoffMode: RunoffMode = "long") {
  return {
    possession_team: s.possession_team, defensive_team: s.defensive_team,
    yardline_100: s.yardline_100, yards_to_go: s.ydstogo,
    score_differential: s.score_differential, game_seconds_remaining: s.game_seconds_remaining,
    possession_timeouts: s.possession_timeouts, defense_timeouts: s.defense_timeouts,
    home_team_has_ball: s.home_team_has_ball, opening_kicking_team: s.opening_kicking_team,
    kicker_id: s.kicker_player_id, possession_spread: s.possession_spread,
    pregame_total: s.pregame_total, go_runoff_mode: runoffMode,
  };
}
async function evaluate(s: Scenario, runoffMode: RunoffMode = "long"): Promise<Decision> {
  const response = await fetch(`${API}/decisions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(decisionPayload(s, runoffMode)) });
  if (!response.ok) throw new Error("Could not evaluate this scenario.");
  return response.json();
}

const calculationMessages = [
  "Building go-for-it outcome probabilities",
  "Adjusting field-goal odds for kicker history",
  "Estimating punt landing outcomes",
  "Applying clock, score, and possession rules",
  "Evaluating the resulting game states",
  "Comparing the expected value of each decision",
];

function CalculationLoader() {
  const [messageIndex, setMessageIndex] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(
      () => setMessageIndex(index => (index+1)%calculationMessages.length),
      1900,
    );
    return () => window.clearInterval(timer);
  }, []);
  return <div className="calculation-loading-screen" role="status" aria-live="polite" aria-label="Calculating fourth-down decision">
    <div className="calculation-loader">
      <div className="calculation-spinner" aria-hidden="true" />
      <span className="kicker">Model evaluation</span>
      <h2>Evaluating the decision</h2>
      <p key={messageIndex}>{calculationMessages[messageIndex]}</p>
      <div className="calculation-progress" aria-hidden="true"><i /></div>
      <small>The first calculation may take longer while the server starts.</small>
    </div>
  </div>;
}

function RunoffSelector({ value, onChange, disabled = false, hasTimeout = true }: { value: RunoffMode; onChange: (mode: RunoffMode) => void; disabled?: boolean; hasTimeout?: boolean }) {
  return <div className="runoff-selector"><span>After a conversion</span>{([
    ["long", "Long runoff · 35s"], ["short", "Short runoff · 15s"], ["stopped", "Clock stopped · 0s"], ["timeout", "Timeout · 1s"],
  ] as Array<[RunoffMode,string]>).filter(([mode]) => mode !== "timeout" || hasTimeout).map(([mode,label]) => <button type="button" key={mode} className={value === mode ? "active" : ""} disabled={disabled} onClick={() => onChange(mode)}>{label}</button>)}</div>;
}

function Situation({ scenario }: { scenario: Scenario }) {
  return <div className="situation">
    <div className="matchup"><span>{scenario.season} · Week {scenario.week}</span><strong>{scenario.away_team} @ {scenario.home_team}</strong></div>
    <div className="situation-grid">
      <div><small>Decision</small><strong>4th & {scenario.ydstogo}</strong></div>
      <div><small>Field position</small><strong>{fieldPosition(scenario)}</strong></div>
      <div><small>Clock</small><strong>Q{scenario.qtr} · {clock(scenario.game_seconds_remaining)}</strong></div>
      <div className="score-pair"><small>Score</small><strong><span>{scenario.possession_team} {scenario.possession_score}</span><span>{scenario.defensive_team} {scenario.defense_score}</span></strong></div>
    </div>
    <div className="context-line"><b>{scenario.possession_team}</b> has possession · {scenario.possession_timeouts} timeouts · pregame line <b>{conventionalSpread(scenario)}</b></div>
  </div>;
}

function GameField({ scenario }: { scenario: Scenario }) {
  const home = scenario.home_team;
  const [primary, secondary] = teamColors[home] ?? ["#164b36", "#fff"];
  const ownYard = 100 - scenario.yardline_100;
  const firstDownYard = Math.min(100, ownYard + scenario.ydstogo);
  const position = (yard: number) => `${((10 + yard) / 120) * 100}%`;
  const scoreFor = (team: string) => team === scenario.possession_team ? scenario.possession_score : scenario.defense_score;
  const timeoutsFor = (team: string) => team === scenario.possession_team ? scenario.possession_timeouts : scenario.defense_timeouts;
  const ballLocation = scenario.yardline_100 === 50
    ? "50"
    : scenario.yardline_100 < 50
      ? `${scenario.defensive_team} ${Math.round(scenario.yardline_100)}`
      : `${scenario.possession_team} ${Math.round(100-scenario.yardline_100)}`;
  const away = scenario.away_team;
  const yardNumbers = [10,20,30,40,50,60,70,80,90];
  return <div className="game-visual">
    <div className="visual-scoreboard">
      {[away,home].map((team,index) => <div className={`score-team team-${team.toLowerCase()} ${index === 0 ? "away" : "home"} ${team === scenario.possession_team ? "has-ball" : ""}`} style={{"--team-primary":teamColors[team]?.[0] ?? "#607080","--team-secondary":teamColors[team]?.[1] ?? "#fff","--logo-background":team === "NYG" ? "#a71930" : team === "NYJ" ? "#fff" : "transparent","--logo-border":team === "NYG" || team === "NYJ" ? "#111" : "transparent"} as Record<string,string>} key={team}><div className="score-logo"><img src={logoUrl(team)} alt={`${team} logo`} /></div><div className="score-team-id"><span>{team}</span><div className="timeout-marks" aria-label={`${timeoutsFor(team)} timeouts remaining`}>{[0,1,2].map(i => <i className={i < timeoutsFor(team) ? "active" : ""} key={i} />)}</div></div><strong>{scoreFor(team)}</strong></div>)}
      <div className="score-clock"><strong>{scenario.qtr === 5 ? "OT" : `${scenario.qtr}${scenario.qtr === 1 ? "st" : scenario.qtr === 2 ? "nd" : scenario.qtr === 3 ? "rd" : "th"}`}</strong><span>{clock(scenario.game_seconds_remaining)}</span></div>
      <div className="down-distance" style={{"--possession-color":teamColors[scenario.possession_team]?.[0] ?? "#607080"} as Record<string,string>}><small>{scenario.possession_team} BALL</small><strong>4TH &amp; {scenario.ydstogo}</strong></div>
      <div className="score-field-position"><small>BALL ON</small><strong>{ballLocation}</strong></div>
    </div>
    <div className={`football-field team-${home.toLowerCase()}`} style={{ "--home-primary": primary, "--home-secondary": secondary } as Record<string,string>}>
      <div className="end-zone left"><img src={logoUrl(home)} alt="" /></div>
      <div className="playing-surface">
        {Array.from({length:21},(_,i) => <i key={i} className={`yard-stripe ${i % 2 === 0 ? "major" : "minor"}`} style={{left:`${i*5}%`}} />)}
        <div className="hash-row top">{Array.from({length:101},(_,i)=><i key={i} style={{left:`${i}%`}} />)}</div>
        <div className="hash-row bottom">{Array.from({length:101},(_,i)=><i key={i} style={{left:`${i}%`}} />)}</div>
        {yardNumbers.map(yard => { const shown = yard <= 50 ? yard : 100-yard; return <span className="yard-number top" key={`t${yard}`} style={{left:`${yard}%`}}>{shown}</span>; })}
        {yardNumbers.map(yard => { const shown = yard <= 50 ? yard : 100-yard; return <span className="yard-number bottom" key={`b${yard}`} style={{left:`${yard}%`}}>{shown}</span>; })}
      </div>
      <div className="end-zone right"><img src={logoUrl(home)} alt="" /></div>
      <div className="scrimmage-line" style={{left:position(ownYard)}}><div className={`on-field-possession team-${scenario.possession_team.toLowerCase()}`}><img src={logoUrl(scenario.possession_team)} alt={`${scenario.possession_team} possession`} /></div></div>
      <div className="first-down-line" style={{left:position(firstDownYard)}} />
    </div>
    <div className="field-legend"><span><i className="blue" />Line of scrimmage</span><span><i className="red" />Line to gain</span><small>{scenario.possession_team} moving left to right</small></div>
  </div>;
}

function ResultBars({ decision, detailed = false }: { decision: Decision; detailed?: boolean }) {
  const usesMargin = decision.decision_objective === "halftime_margin";
  return <div className="result-block"><div className="metric-label">{usesMargin ? "Q2 recommendation · expected halftime margin" : "Expected win probability"}</div><div className="result-bars">{decision.actions.map(a =>
    <div className={`result-row ${a.action === decision.recommendation ? "winner" : ""} ${detailed ? "has-details" : ""}`} key={a.action} tabIndex={detailed ? 0 : undefined}>
      <div><span>{labels[a.action]}</span><strong>{usesMargin && a.expected_halftime_margin !== null ? `${a.expected_halftime_margin >= 0 ? "+" : ""}${a.expected_halftime_margin.toFixed(2)} pts` : `${(a.expected_win_probability * 100).toFixed(1)}%`} <small>{usesMargin ? `· ${(a.expected_win_probability * 100).toFixed(1)}% WP` : "WP"}</small></strong></div>
      <div className="bar"><i style={{ width: `${a.expected_win_probability * 100}%` }} /></div>
      {a.action === "go" && decision.timeout_after_conversion_recommended && decision.timeout_after_conversion_wp_gain !== null && <div className="timeout-flag">Call timeout after a conversion <strong>+{(decision.timeout_after_conversion_wp_gain * 100).toFixed(1)}% WP</strong></div>}
      {detailed && <div className="outcome-popover" role="tooltip">
        <div className="popover-head"><strong>{labels[a.action]}</strong><span>Why {(a.expected_win_probability * 100).toFixed(1)}% WP?</span></div>
      <div className="outcome-columns"><span>Possibility</span><span>Probability</span><span>Resulting WP</span><span>Contribution</span></div>
        {a.outcomes.map(outcome => <div className="outcome-detail" key={outcome.outcome}>
          <span>{outcomeLabel(outcome.outcome)}</span>
          <span>{(outcome.probability * 100).toFixed(1)}%</span>
          <span>{(outcome.resulting_win_probability * 100).toFixed(1)}%</span>
          <span>{(outcome.probability * outcome.resulting_win_probability * 100).toFixed(1)}</span>
        </div>)}
        <div className="popover-total"><span>Expected win probability</span><strong>{(a.expected_win_probability * 100).toFixed(1)}%</strong></div>
      </div>}
    </div>)}</div></div>;
}

function GuessGame() {
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [guess, setGuess] = useState<ActionName | null>(null);
  const [lockedCorrect, setLockedCorrect] = useState<boolean | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [score, setScore] = useState({ right: 0, total: 0 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [runoffMode, setRunoffMode] = useState<RunoffMode>("long");
  const [filterQuery, setFilterQuery] = useState("");
  const [gameScoreMin, setGameScoreMin] = useState("");
  const [gameScoreMax, setGameScoreMax] = useState("");

  async function next(query = filterQuery) {
    setLoading(true); setGuess(null); setLockedCorrect(null); setDecision(null); setError("");
    try {
      const suffix = query ? `&${query}` : "";
      const r = await fetch(`${API}/scenarios/random?season_from=2018&season_to=2025${suffix}`);
      if (!r.ok) throw new Error("Could not load a historical situation.");
      const drawn: Scenario = await r.json();
      setScenario(drawn);
      if (drawn.possession_timeouts === 0 && runoffMode === "timeout") setRunoffMode("long");
    } catch { setError("The model API is offline. Start the backend on port 8000, then try again."); }
    finally { setLoading(false); }
  }
  useEffect(() => { void next(""); }, []);
  function applyGameFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    const params = new URLSearchParams();
    values.getAll("game_quarter").forEach(value => params.append("quarter", String(value)));
    const scoreMin = String(values.get("game_score_min") ?? "");
    const scoreMax = String(values.get("game_score_max") ?? "");
    if (scoreMin !== "") params.set("score_diff_min", scoreMin);
    if (scoreMax !== "") params.set("score_diff_max", scoreMax);
    const minMinutes = String(values.get("game_min_time_minutes") ?? "");
    const minSeconds = String(values.get("game_min_time_seconds") ?? "");
    if (minMinutes !== "" || minSeconds !== "") params.set("clock_seconds_min", String(Number(minMinutes || 0)*60+Number(minSeconds || 0)));
    const maxMinutes = String(values.get("game_max_time_minutes") ?? "");
    const maxSeconds = String(values.get("game_max_time_seconds") ?? "");
    if (maxMinutes !== "" || maxSeconds !== "") params.set("clock_seconds_max", String(Number(maxMinutes || 0)*60+Number(maxSeconds || 0)));
    const query = params.toString();
    setFilterQuery(query);
    void next(query);
  }
  async function choose(action: ActionName) {
    if (!scenario || guess) return;
    setGuess(action); setLoading(true);
    try {
      const result = await evaluate(scenario, runoffMode); setDecision(result);
      const correct = result.recommendation === action;
      setLockedCorrect(correct);
      setScore(v => ({ right: v.right + Number(correct), total: v.total + 1 }));
    } catch (e) { setError(e instanceof Error ? e.message : "Evaluation failed."); }
    finally { setLoading(false); }
  }
  const scorePercent = score.total ? Math.round((score.right / score.total) * 100) : 0;
  return <section className="mode-layout">
    <div className="panel game-panel">
      <div className="panel-head"><div><span className="kicker">Decision game</span><h2>What would you do?</h2></div><div className="score">{scorePercent}<small>% · {score.right}/{score.total}</small></div></div>
      {loading && !scenario ? <div className="empty-state">Drawing a situation…</div> : scenario && <>
        <GameField scenario={scenario} />
        <div className="choice-grid">{(["go", "field_goal", "punt"] as ActionName[]).map(action =>
          <button type="button" key={action} disabled={!!guess || loading} onClick={() => choose(action)} className={guess === action ? "selected" : ""}>{labels[action]}</button>)}</div>
        {loading && guess ? <CalculationLoader /> : decision && <div className={`reveal ${lockedCorrect ? "correct" : "incorrect"}`}>
          <span>{lockedCorrect ? "Correct" : "Incorrect"}</span>
          <h3>Recommendation: {labels[decision.recommendation]}</h3>
          <p className="hover-hint game-hint">Hover or focus on an option to inspect its outcome branches.</p>
          <ResultBars decision={decision} detailed />
          <button type="button" className="next" onClick={() => void next()}>Next situation →</button>
        </div>}
      </>}
      {error && <p className="error">{error}</p>}
    </div>
    <div className="game-sidebar">
      <aside className="panel explainer"><span className="kicker">Rules</span><h3>Match the model</h3><p>Each round shows a real NFL fourth down. Choose what you would do before the model recommendation is revealed.</p><p>Your score is the percentage of rounds in which your choice matches the model. The score does not depend on what the team actually did or what happened afterward.</p><p>The model uses win probability in Q1, Q3, and Q4, and expected halftime margin in Q2.</p></aside>
      <form className="panel game-filters filter-dropdown" onSubmit={applyGameFilters}>
        <div className="game-filter-heading"><span className="kicker">Game filters</span><strong>Choose situations</strong></div>
        <div className="filter-categories game-filter-categories">
          <div className="filter-group"><button type="button">Quarter <span>⌄</span></button><div className="group-options check-options"><span>Select quarters</span>{[1,2,3,4].map(q => <label className="check" key={q}><input name="game_quarter" type="checkbox" value={q} />Q{q}</label>)}</div></div>
          <div className="filter-group"><button type="button">Game clock <span>⌄</span></button><div className="group-options clock-options"><div className="clock-range"><span>Minimum time shown</span><label>Minutes<input name="game_min_time_minutes" type="number" min="0" max="15" placeholder="Min" /></label><label>Seconds<input name="game_min_time_seconds" type="number" min="0" max="59" placeholder="Sec" /></label></div><div className="clock-range"><span>Maximum time shown</span><label>Minutes<input name="game_max_time_minutes" type="number" min="0" max="15" placeholder="Min" /></label><label>Seconds<input name="game_max_time_seconds" type="number" min="0" max="59" placeholder="Sec" /></label></div></div></div>
          <div className="filter-group"><button type="button">Score margin <span>⌄</span></button><div className="group-options two"><label>Minimum<input name="game_score_min" type="number" min="-60" max="60" placeholder="-60" onChange={event => setGameScoreMin(event.target.value)} />{gameScoreMin && <small className="margin-meaning">{describeMargin(gameScoreMin)}</small>}</label><label>Maximum<input name="game_score_max" type="number" min="-60" max="60" placeholder="60" onChange={event => setGameScoreMax(event.target.value)} />{gameScoreMax && <small className="margin-meaning">{describeMargin(gameScoreMax)}</small>}</label></div></div>
          <button className="filter-search" type="submit" disabled={loading}>{loading ? "Loading…" : "Apply & draw"}</button>
        </div>
        <small className="game-filter-note">Clock values are the time displayed within the selected quarter.</small>
      </form>
    </div>
  </section>;
}

function Explorer() {
  const [page, setPage] = useState<ScenarioPage | null>(null);
  const [selected, setSelected] = useState<Scenario | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [runoffMode, setRunoffMode] = useState<RunoffMode>("long");
  const [scoreMin, setScoreMin] = useState("");
  const [scoreMax, setScoreMax] = useState("");
  async function search(event?: FormEvent<HTMLFormElement>, offset = 0) {
    event?.preventDefault(); setLoading(true); setError(""); setSelected(null); setDecision(null);
    const form = event?.currentTarget ?? document.querySelector<HTMLFormElement>("#filter-form");
    if (!form) return;
    const values = new FormData(form); const params = new URLSearchParams({ limit: "20", offset: String(offset) });
    values.forEach((value, key) => {
      if (!key.includes("_time_") && String(value) !== "") {
        if (key === "quarter" || key === "model_recommendation") params.append(key, String(value));
        else params.set(key, String(value));
      }
    });
    const minMinutes = String(values.get("min_time_minutes") ?? "");
    const minSeconds = String(values.get("min_time_seconds") ?? "");
    if (minMinutes !== "" || minSeconds !== "") {
      params.set("clock_seconds_min", String(Number(minMinutes || 0) * 60 + Number(minSeconds || 0)));
    }
    const maxMinutes = String(values.get("max_time_minutes") ?? "");
    const maxSeconds = String(values.get("max_time_seconds") ?? "");
    if (maxMinutes !== "" || maxSeconds !== "") {
      params.set("clock_seconds_max", String(Number(maxMinutes || 0) * 60 + Number(maxSeconds || 0)));
    }
    try {
      const r = await fetch(`${API}/scenarios?${params}`);
      if (!r.ok) {
        const problem = await r.json().catch(() => null);
        throw new Error(problem?.detail ?? "Could not search scenarios.");
      }
      setPage(await r.json());
    }
    catch (e) { setError(e instanceof Error ? e.message : "Search failed."); } finally { setLoading(false); }
  }
  async function inspect(s: Scenario) {
    setSelected(s); setDecision(null); setLoading(true);
    const selectedRunoff = s.possession_timeouts === 0 && runoffMode === "timeout" ? "long" : runoffMode;
    if (selectedRunoff !== runoffMode) setRunoffMode(selectedRunoff);
    window.setTimeout(() => document.getElementById("selected-play")?.scrollIntoView({ behavior: "smooth", block: "start" }), 0);
    try { setDecision(await evaluate(s, selectedRunoff)); } catch { setError("Could not evaluate play."); } finally { setLoading(false); }
  }
  async function changeRunoffMode(mode: RunoffMode) {
    setRunoffMode(mode);
    if (!selected) return;
    setLoading(true); setDecision(null);
    try { setDecision(await evaluate(selected, mode)); } catch { setError("Could not evaluate play."); } finally { setLoading(false); }
  }
  return <section className="explorer-layout">
      <form id="filter-form" className="panel filters filter-dropdown merged-filter-bar" onSubmit={e => search(e)}>
        <div className="filter-bar-heading"><span className="kicker">Historical database</span><strong>Find situations</strong></div>
        <div className="filter-categories">
          <div className="filter-group"><button type="button">Season <span>⌄</span></button><div className="group-options two"><label>From<input name="season_from" type="number" defaultValue="2018" min="2016" max="2025" /></label><label>Through<input name="season_to" type="number" defaultValue="2025" min="2016" max="2025" /></label></div></div>
          <div className="filter-group"><button type="button">Team <span>⌄</span></button><div className="group-options"><label>Team<select name="team"><option value="">Any team</option>{teams.map(team => <option key={team}>{team}</option>)}</select></label></div></div>
          <div className="filter-group"><button type="button">Quarter <span>⌄</span></button><div className="group-options check-options"><span>Select quarters</span>{[1,2,3,4].map(q => <label className="check" key={q}><input name="quarter" type="checkbox" value={q} />Q{q}</label>)}</div></div>
          <div className="filter-group"><button type="button">Actual call <span>⌄</span></button><div className="group-options"><label>Decision<select name="actual_decision"><option value="">Any call</option><option value="go">Go</option><option value="field_goal">Field goal</option><option value="punt">Punt</option></select></label></div></div>
          <div className="filter-group"><button type="button">Model recommendation <span>⌄</span></button><div className="group-options check-options model-options"><span>Select recommendations</span>{(["go","field_goal","punt"] as ActionName[]).map(action => <label className="check" key={action}><input name="model_recommendation" type="checkbox" value={action} />{labels[action]}</label>)}</div></div>
          <div className="filter-group"><button type="button">Yards to go <span>⌄</span></button><div className="group-options two"><label>Minimum<input name="ydstogo_min" type="number" min="0" step="0.5" placeholder="Any" /></label><label>Maximum<input name="ydstogo_max" type="number" min="0" step="0.5" placeholder="Any" /></label></div></div>
          <div className="filter-group"><button type="button">Field position <span>⌄</span></button><div className="group-options two"><label>Min yards from end zone<input name="yardline_100_min" type="number" min="1" max="99" placeholder="1" /></label><label>Max yards from end zone<input name="yardline_100_max" type="number" min="1" max="99" placeholder="99" /></label></div></div>
          <div className="filter-group"><button type="button">Score margin <span>⌄</span></button><div className="group-options two"><label>Minimum<input name="score_diff_min" type="number" min="-60" max="60" placeholder="-60" onChange={event => setScoreMin(event.target.value)} />{scoreMin && <small className="margin-meaning">{describeMargin(scoreMin)}</small>}</label><label>Maximum<input name="score_diff_max" type="number" min="-60" max="60" placeholder="60" onChange={event => setScoreMax(event.target.value)} />{scoreMax && <small className="margin-meaning">{describeMargin(scoreMax)}</small>}</label></div></div>
          <div className="filter-group"><button type="button">Game clock <span>⌄</span></button><div className="group-options clock-options"><div className="clock-range"><span>Minimum time shown</span><label>Minutes<input name="min_time_minutes" type="number" min="0" max="15" placeholder="Min" /></label><label>Seconds<input name="min_time_seconds" type="number" min="0" max="59" placeholder="Sec" /></label></div><div className="clock-range"><span>Maximum time shown</span><label>Minutes<input name="max_time_minutes" type="number" min="0" max="15" placeholder="Min" /></label><label>Seconds<input name="max_time_seconds" type="number" min="0" max="59" placeholder="Sec" /></label></div></div></div>
          <button className="filter-search" type="submit" disabled={loading}>{loading ? "Searching…" : "Search"}</button>
        </div>
        {error && <p className="error">{error}</p>}
      </form>
    {selected && <div id="selected-play" className="panel inspection"><GameField scenario={selected} /><p className="description">{selected.desc}</p>{!isGoalToGo(selected) && <RunoffSelector value={runoffMode} onChange={changeRunoffMode} disabled={loading} hasTimeout={selected.possession_timeouts > 0} />}{loading ? <CalculationLoader /> : decision ? <><div className="model-call">Model recommendation <strong>{labels[decision.recommendation]}</strong></div><p className="hover-hint">Hover or focus on an option to inspect its outcome branches.</p><ResultBars decision={decision} detailed /></> : <div className="empty-state small">Evaluating…</div>}</div>}
    <div className="panel plays">
      <div className="panel-head"><div><span className="kicker">Results</span><h2>{page ? `${page.total.toLocaleString()}${page.total_is_exact ? "" : "+"} matching plays` : "Build a search"}</h2></div></div>
      {!page ? <div className="empty-state">Choose filters to explore matching historical decisions.</div> : <>
        <div className="play-list">{page.scenarios.map(s => <button type="button" className="play-row" key={`${s.game_id}-${s.play_id}`} onClick={() => inspect(s)}>
          <span className="call-pair"><span className={`call ${s.actual_decision}`}>Actual: {labels[s.actual_decision]}</span>{s.model_recommendation && <span className={`call model ${s.model_recommendation}`}>Model: {labels[s.model_recommendation]}</span>}</span>
          <div><strong>{s.possession_team} · 4th & {s.ydstogo} at {fieldPosition(s)}</strong><small>{s.season} W{s.week} · Q{s.qtr} {clock(s.game_seconds_remaining)} · score {s.score_differential > 0 ? "+" : ""}{s.score_differential}</small></div><span>→</span>
        </button>)}</div>
        <div className="pagination"><button type="button" disabled={page.offset === 0 || loading} onClick={() => search(undefined, Math.max(0, page.offset-page.limit))}>Previous</button><span>{page.scenarios.length ? `${page.offset+1}–${page.offset+page.scenarios.length}` : "No results"}</span><button type="button" disabled={!page.has_more || loading} onClick={() => search(undefined, page.offset+page.limit)}>Next</button></div>
      </>}
    </div>
  </section>;
}

function ScenarioBuilder() {
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [runoffMode, setRunoffMode] = useState<RunoffMode>("long");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [builderTimeouts, setBuilderTimeouts] = useState(2);
  const [builderYardsToGo, setBuilderYardsToGo] = useState(2);
  const [builderOwnYard, setBuilderOwnYard] = useState(45);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setLoading(true); setError(""); setDecision(null);
    const values = new FormData(event.currentTarget);
    const offense = String(values.get("offense"));
    const defense = String(values.get("defense"));
    if (offense === defense) { setError("Choose two different teams."); setLoading(false); return; }
    const qtr = Number(values.get("qtr"));
    const quarterSeconds = Number(values.get("minutes")) * 60 + Number(values.get("seconds"));
    const offenseScore = Number(values.get("offense_score"));
    const defenseScore = Number(values.get("defense_score"));
    const homeHasBall = values.get("home_has_ball") === "on";
    const effectiveRunoff = builderTimeouts === 0 && runoffMode === "timeout" ? "long" : runoffMode;
    if (effectiveRunoff !== runoffMode) setRunoffMode(effectiveRunoff);
    const built: Scenario = {
      game_id: "custom", play_id: 0, season: 2026, week: 0, season_type: "CUSTOM",
      possession_team: offense, defensive_team: defense,
      home_team: homeHasBall ? offense : defense, away_team: homeHasBall ? defense : offense,
      qtr, ydstogo: Number(values.get("ydstogo")),
      yardline_100: 100 - Number(values.get("own_yard")),
      game_seconds_remaining: (4 - qtr) * 900 + quarterSeconds,
      possession_timeouts: Number(values.get("offense_timeouts")),
      defense_timeouts: Number(values.get("defense_timeouts")),
      score_differential: offenseScore - defenseScore,
      possession_score: offenseScore, defense_score: defenseScore,
      home_team_has_ball: homeHasBall,
      possession_spread: -Number(values.get("spread")),
      pregame_total: Number(values.get("total")),
      opening_kicking_team: values.get("offense_kicked_opening") === "on" ? offense : defense,
      kicker_player_id: null, kicker_player_name: null, desc: "Custom scenario",
      actual_decision: "go", model_recommendation: null,
    };
    setScenario(built);
    try { setDecision(await evaluate(built, effectiveRunoff)); }
    catch { setError("Could not evaluate the custom scenario."); }
    finally { setLoading(false); }
  }

  async function changeRunoffMode(mode: RunoffMode) {
    setRunoffMode(mode);
    if (!scenario) return;
    setLoading(true); setDecision(null);
    try { setDecision(await evaluate(scenario, mode)); }
    catch { setError("Could not reevaluate the custom scenario."); }
    finally { setLoading(false); }
  }

  return <section className="builder-layout">
    <form className="panel builder-form" onSubmit={submit}>
      <div className="panel-head"><div><span className="kicker">Scenario builder</span><h2>Construct a fourth down</h2></div></div>
      <div className="builder-grid">
        <label>Possession team<select name="offense" defaultValue="BUF">{teams.map(t => <option key={t}>{t}</option>)}</select></label>
        <label>Defensive team<select name="defense" defaultValue="KC">{teams.map(t => <option key={t}>{t}</option>)}</select></label>
        <label>Possession score<input name="offense_score" type="number" min="0" max="70" defaultValue="20" required /></label>
        <label>Defense score<input name="defense_score" type="number" min="0" max="70" defaultValue="23" required /></label>
        <label>Quarter<select name="qtr" defaultValue="4">{[1,2,3,4].map(q => <option key={q} value={q}>Q{q}</option>)}</select></label>
        <label>Clock minutes shown<input name="minutes" type="number" min="0" max="15" defaultValue="5" required /></label>
        <label>Clock seconds shown<input name="seconds" type="number" min="0" max="59" defaultValue="0" required /></label>
        <label>Yards to go<input name="ydstogo" type="number" min="0.5" max="40" step="0.5" defaultValue="2" required onChange={event => setBuilderYardsToGo(Number(event.target.value))} /></label>
        <label>Ball at possession own yard<input name="own_yard" type="number" min="1" max="99" step="0.5" defaultValue="45" required onChange={event => setBuilderOwnYard(Number(event.target.value))} /></label>
        <label>Possession timeouts<select name="offense_timeouts" defaultValue="2" onChange={event => { const value = Number(event.target.value); setBuilderTimeouts(value); if (value === 0 && runoffMode === "timeout") setRunoffMode("long"); }}>{[0,1,2,3].map(n => <option key={n}>{n}</option>)}</select></label>
        <label>Defense timeouts<select name="defense_timeouts" defaultValue="3">{[0,1,2,3].map(n => <option key={n}>{n}</option>)}</select></label>
        <label>Possession-team spread<input name="spread" type="number" min="-30" max="30" step="0.5" defaultValue="-2.5" required /></label>
        <label>Pregame total<input name="total" type="number" min="20" max="80" step="0.5" defaultValue="47.5" required /></label>
        <label className="builder-check"><input name="offense_kicked_opening" type="checkbox" defaultChecked />Possession team kicked opening kickoff</label>
        <label className="builder-check"><input name="home_has_ball" type="checkbox" />Possession team is home</label>
      </div>
      {builderYardsToGo < 100-builderOwnYard && <RunoffSelector value={runoffMode} onChange={changeRunoffMode} disabled={loading} hasTimeout={builderTimeouts > 0} />}
      <button className="builder-submit" type="submit" disabled={loading}>{loading ? "Evaluating…" : "Evaluate scenario"}</button>
      {error && <p className="error">{error}</p>}
    </form>
    <div className="panel builder-result">
      {!scenario ? <div className="empty-state">Enter a situation and evaluate the model’s decision.</div> : <>
        <GameField scenario={scenario} />
        {loading ? <CalculationLoader /> : decision ? <><div className="model-call">Model recommendation <strong>{labels[decision.recommendation]}</strong></div><p className="hover-hint">Hover or focus on an option to inspect its outcome branches.</p><ResultBars decision={decision} detailed /></> : <div className="empty-state small">Evaluating…</div>}
      </>}
    </div>
  </section>;
}

function ModelGuide() {
  return <section className="model-guide">
    <div className="panel guide-hero">
      <span className="kicker">Model guide</span>
      <h2>The fourth down decision model</h2>
      <p>Going for it, kicking a field goal, and punting can each lead to several results. This project estimates how likely those results are, what the game would look like afterward, and which choice has the highest expected value.</p>
      <p>Try a situation in the decision game, examine a historical play, or build your own. This guide explains the calculation behind the recommendation.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">01 / The calculation</span><h2>Calculating a recommendation</h2></div>
      <p className="guide-lead">All three actions start from the same fourth down. Each action model assigns probabilities to its possible results. The transition code turns each result into a new game situation. A value model scores that situation, and the result with the highest probability weighted total becomes the recommendation.</p>
      <div className="pipeline" aria-label="How a fourth down recommendation is calculated">
        <div><b>1</b><strong>Choose an action</strong><p>Go for it, kick a field goal, or punt.</p></div>
        <i>→</i>
        <div><b>2</b><strong>Estimate outcomes</strong><p>The action model assigns a probability to each possible result.</p></div>
        <i>→</i>
        <div><b>3</b><strong>Update the game</strong><p>Each result produces a new score, clock, possession, and field position.</p></div>
        <i>→</i>
        <div><b>4</b><strong>Compare values</strong><p>The value model scores each new situation. Probabilities weight those values.</p></div>
      </div>
      <div className="guide-equation"><span>For each action</span><strong>Expected value = sum of (outcome probability × value of the resulting situation)</strong></div>
      <p className="guide-note">The value is win probability in quarters 1, 3, and 4. In quarter 2, it is expected point margin at halftime. The team facing fourth down stays the reference point even when possession changes.</p>
    </div>

    <div className="guide-section-head guide-standalone"><span className="kicker">02 / Action models</span><h2>Action outcome models</h2><p>Each model predicts a distribution of results. The three tasks have different outcomes, so they use different methods.</p></div>
    <div className="guide-grid action-grid">
      <div className="guide-action-stack">
        <article className="panel guide-card"><span className="action-chip go">Go for it</span><h3>Multinomial logistic regression</h3><p>To evaluate going for it, the engine needs a resulting game state for each possible outcome. The live model assigns probabilities to three outcomes: a failed conversion, a conversion without a touchdown, and a touchdown. It calculates a score for each outcome from yards to go, field position, score, clock, and other information available before the snap. A softmax function turns those scores into probabilities that sum to 100 percent. A separately fitted model handles attempts of two yards or less.</p><p>After assigning those probabilities, the engine builds a game state for each outcome so the win probability or halftime margin model can use it. A touchdown has a defined scoring result, so no yard gain needs to be assumed. For a conversion without a touchdown, the engine assumes a gain of three yards, or enough to pass the first-down marker by half a yard, whichever is greater. For a failed conversion, it assumes no gain and gives the opponent possession at the original line of scrimmage.</p></article>
        <article className="panel guide-card"><span className="action-chip punt">Punt</span><h3>Multiclass CatBoost</h3><p>The model assigns probabilities to 11 results. Eight describe where the receiving team starts: its own 1–5, 6–10, 11–15, 16–20, 21–30, 31–40, or 41–50 yard line, or in the opponent&apos;s half. The other three are a touchback, a return touchdown, and a kicking team recovery. Blocked punts are handled separately.</p><p>To build a game state for each bounded range, the engine uses its middle yard line. When a range has two middle yards, it uses the lower one: 21–30 becomes the receiving team&apos;s 25-yard line. The open-ended opponent-half range uses its 56-yard line. Touchbacks and the other special outcomes follow their own transition rules.</p><p>I compared logistic regression, XGBoost, and CatBoost for this task. CatBoost had the lowest log loss on the recorded test split, although the scores were close. That comparison is why I retained it; the model does not rely on CatBoost&apos;s special handling of categorical inputs.</p></article>
      </div>
      <article className="panel guide-card">
        <span className="action-chip field_goal">Field goal</span>
        <h3>Distance curve and kicker adjustment</h3>
        <p>The model starts with a league make probability based on kick distance. Logistic regression fits a cubic spline: one smooth curve with pieces spanning 18–27, 27–33, 33–38, 38–44, 44–49, and 49–57 yards. The boundaries come from the training distances. Above 57 yards, a separate rule reduces the 57-yard probability in a straight line to zero at 70 yards.</p>
        <p>The distance-based baseline gives the model&apos;s current make probability before accounting for the kicker. If the kicker is known, the model adjusts that probability for general ability and long-kick ability:</p>
        <div className="guide-formula" role="math" aria-label="Kicker make probability equals sigmoid of baseline probability log odds plus the general kicker adjustment plus the distance weighted long kick adjustment.">
          <span>p<sub>make</sub>(d, k) = σ(logit(p<sub>base</sub>(d)) + α<sub>k</sub> + w<sub>long</sub>(d)β<sub>k</sub>)</span>
        </div>
        <div className="guide-piecewise" aria-label="Long kick weight: zero through 45 yards; distance minus 45 divided by five between 45 and 50 yards; one from 50 yards onward.">
          <span>w<sub>long</sub>(d) =</span><span className="guide-piecewise-brace" aria-hidden="true">&#123;</span>
          <span className="guide-piecewise-cases"><span>0 <small>for d ≤ 45</small></span><span>(d − 45) / 5 <small>for 45 &lt; d &lt; 50</small></span><span>1 <small>for d ≥ 50</small></span></span>
        </div>
        <p>Here, d is kick distance, k is the kicker, and p<sub>base</sub>(d) is the current distance-based baseline. α<sub>k</sub> is the kicker&apos;s general ability adjustment at every distance. β<sub>k</sub> is an additional long-kick adjustment, multiplied by w<sub>long</sub>(d) so it only takes effect above 45 yards.</p>
        <div className="guide-formula" role="math" aria-label="Sigmoid of logit of a probability equals the original probability. Logit of sigmoid of a log odds value equals the original log odds value.">
          <span>σ(logit(p)) = p</span>
          <span>logit(σ(z)) = z</span>
        </div>
        <p>Logit converts a probability p to log odds z. The model adds the kicker adjustments to those log odds, then σ converts them back to a probability. Above 57 yards, p<sub>base</sub>(d) follows the separate rule that reduces the 57-yard probability to zero at 70 yards.</p>
        <p>The kicker&apos;s makes and misses are compared with the difficulty of those attempts. Bayesian prior estimates centered on league average limit how far the kicker adjustments move with little data. For an unknown kicker, both kicker adjustments are zero.</p>
        <p>The final calculation has seven outcome branches: made, missed, and five blocked-kick results. A made kick adds three points and leads to a kickoff. A miss gives the defense possession at the spot of the kick, or its own 20-yard line if that is farther forward. For blocked kicks, the defense&apos;s resulting position is grouped by gain relative to the original line of scrimmage: zero or fewer yards, 1–10, 11–20, 21–40, or 41 or more. Each range uses a representative gain to build its resulting game state. The overall block probability is fixed at 1.8 percent.</p>
      </article>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">03 / Game state transitions</span><h2>Updating the game state</h2></div>
      <p className="guide-lead">The three action models assign probabilities to possible results, but those results still need to become valid game states before the win probability or halftime margin model can evaluate them. The transition code accounts for time used by the play and possible clock runoff afterward, including timeouts and the two minute warning. It also handles scoring plays, extra points, kickoffs, and the end of a quarter or half.</p>
      <p className="guide-note">Each resulting state has the correct score, clock, possession, field position, down and distance, and timeouts. When possession changes, the engine converts the value model&apos;s result back to the perspective of the team that originally faced fourth down before comparing the three actions.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">04 / State value models</span><h2>Win probability and halftime margin</h2></div>
      <div className="guide-grid detail-grid">
        <article className="guide-value-card"><span>Quarters 1, 3, and 4</span><h3>Win probability</h3><p>A separate logistic regression is fitted for each quarter. It combines game state inputs, then uses a sigmoid function to estimate a chance of winning between zero and 100 percent. Separate fits allow the effects of score and time to vary by quarter. The fourth quarter model also includes score difference multiplied by time remaining.</p><p>For each action, the engine multiplies each outcome&apos;s probability by the resulting win probability and adds the products. The largest expected win probability wins.</p></article>
        <article className="guide-value-card"><span>Quarter 2</span><h3>Expected halftime margin</h3><p>A Ridge regression estimates the team&apos;s point margin at halftime from the resulting game state. Ridge regression fits weighted inputs while limiting large coefficients. The model includes interactions between time to halftime and both score and field position.</p><p>The same probability weighted calculation is used here, but its values are expected halftime margins in points. The action with the highest expected halftime margin is recommended.</p></article>
      </div>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">05 / Model objective</span><h2>The second quarter objective</h2></div>
      <p className="guide-lead">A team&apos;s objective changes as the clock runs down. Early in a game, improving the expected score margin is a useful way to value a decision because many possessions remain. Near the end, a team trailing by four needs a touchdown. It may choose a play with a better chance of scoring even if that play also carries a greater risk of a turnover or an opposing touchdown. The play could have a lower expected point margin than a safer option while still giving the team a better chance to win. At that stage, the size of a loss matters less than the chance of avoiding one.</p>
      <p className="guide-lead">The historical analysis found that second quarter choices, especially near halftime, were more closely associated with halftime margin than with game win probability. That motivated using expected halftime margin for Q2 recommendations. The other quarters use win probability.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">06 / Model inputs</span><h2>Features used by the models</h2></div>
      <ul className="feature-list">
        <li><strong>Pregame spread and point total.</strong> The spread is expressed from the team with the ball&apos;s perspective. Both inputs are used by the go, win probability, and halftime margin models.</li>
        <li><strong>Yards-to-go category.</strong> The go model uses exact yards to go and a category of 1–5, 6–9, or 10+ yards. A separate go model handles attempts needing two yards or less.</li>
        <li><strong>Scoring-state index.</strong> A tie is 0. Margins of 1–3, 4–8, 9–11, and 12–15 points become 1, 2, 3, and 4; larger margins are divided by 3.5. Leads are positive and deficits negative. The win probability models use this value.</li>
        <li><strong>Score × game time.</strong> The fourth-quarter win probability model uses score difference multiplied by game seconds remaining.</li>
        <li><strong>Score and field position × time to halftime.</strong> The halftime margin model uses both interactions with seconds remaining in the half.</li>
      </ul>
    </div>
  </section>;
}

export default function Home() {
  const [mode, setMode] = useState<"game" | "explorer" | "builder" | "guide">("game");
  return <main>
    <header className="hero"><div><div className="eyebrow">Fourth Down Decision Lab</div><h1>Fourth down decisions</h1><p>Compare your decision with the model and investigate fourth downs from NFL games.</p></div>
      <nav><button className={mode === "game" ? "active" : ""} onClick={() => setMode("game")}>Decision game</button><button className={mode === "explorer" ? "active" : ""} onClick={() => setMode("explorer")}>Scenario explorer</button><button className={mode === "builder" ? "active" : ""} onClick={() => setMode("builder")}>Scenario builder</button><button className={mode === "guide" ? "active" : ""} onClick={() => setMode("guide")}>How it works</button></nav>
    </header>
    {mode === "game" ? <GuessGame /> : mode === "explorer" ? <Explorer /> : mode === "builder" ? <ScenarioBuilder /> : <ModelGuide />}
    <footer><span>Decision quality, not outcome hindsight.</span><span>Historical plays: nflverse 2016–2025</span></footer>
  </main>;
}
