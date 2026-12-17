"use client";

import Image from "next/image";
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
    outcomes: Array<{ outcome: string; probability: number; resulting_halftime_margin: number | null; resulting_win_probability: number }> }>;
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

function CalculationLoader() {
  return <div className="empty-state" role="status">Calculating expected values…</div>;
}

function RunoffSelector({ value, onChange, disabled = false, hasTimeout = true }: { value: RunoffMode; onChange: (mode: RunoffMode) => void; disabled?: boolean; hasTimeout?: boolean }) {
  return <div className="runoff-selector"><span>After a conversion</span>{([
    ["long", "Long runoff · 35s"], ["short", "Short runoff · 15s"], ["stopped", "Clock stopped · 0s"], ["timeout", "Timeout · 1s"],
  ] as Array<[RunoffMode,string]>).filter(([mode]) => mode !== "timeout" || hasTimeout).map(([mode,label]) => <button type="button" key={mode} className={value === mode ? "active" : ""} disabled={disabled} onClick={() => onChange(mode)}>{label}</button>)}</div>;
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
      {[away,home].map((team,index) => <div className={`score-team team-${team.toLowerCase()} ${index === 0 ? "away" : "home"} ${team === scenario.possession_team ? "has-ball" : ""}`} style={{"--team-primary":teamColors[team]?.[0] ?? "#607080","--team-secondary":teamColors[team]?.[1] ?? "#fff","--logo-background":team === "NYG" ? "#a71930" : team === "NYJ" ? "#fff" : "transparent","--logo-border":team === "NYG" || team === "NYJ" ? "#111" : "transparent"} as Record<string,string>} key={team}><div className="score-logo"><Image unoptimized width={64} height={64} src={logoUrl(team)} alt={`${team} logo`} /></div><div className="score-team-id"><span>{team}</span><div className="timeout-marks" aria-label={`${timeoutsFor(team)} timeouts remaining`}>{[0,1,2].map(i => <i className={i < timeoutsFor(team) ? "active" : ""} key={i} />)}</div></div><strong>{scoreFor(team)}</strong></div>)}
      <div className="score-clock"><strong>{scenario.qtr === 5 ? "OT" : `${scenario.qtr}${scenario.qtr === 1 ? "st" : scenario.qtr === 2 ? "nd" : scenario.qtr === 3 ? "rd" : "th"}`}</strong><span>{clock(scenario.game_seconds_remaining)}</span></div>
      <div className="down-distance" style={{"--possession-color":teamColors[scenario.possession_team]?.[0] ?? "#607080"} as Record<string,string>}><small>{scenario.possession_team} BALL</small><strong>4TH &amp; {scenario.ydstogo}</strong></div>
      <div className="score-field-position"><small>BALL ON</small><strong>{ballLocation}</strong></div>
    </div>
    <div className={`football-field team-${home.toLowerCase()}`} style={{ "--home-primary": primary, "--home-secondary": secondary } as Record<string,string>}>
      <div className="end-zone left"><Image unoptimized width={64} height={64} src={logoUrl(home)} alt="" /></div>
      <div className="playing-surface">
        {Array.from({length:21},(_,i) => <i key={i} className={`yard-stripe ${i % 2 === 0 ? "major" : "minor"}`} style={{left:`${i*5}%`}} />)}
        <div className="hash-row top">{Array.from({length:101},(_,i)=><i key={i} style={{left:`${i}%`}} />)}</div>
        <div className="hash-row bottom">{Array.from({length:101},(_,i)=><i key={i} style={{left:`${i}%`}} />)}</div>
        {yardNumbers.map(yard => { const shown = yard <= 50 ? yard : 100-yard; return <span className="yard-number top" key={`t${yard}`} style={{left:`${yard}%`}}>{shown}</span>; })}
        {yardNumbers.map(yard => { const shown = yard <= 50 ? yard : 100-yard; return <span className="yard-number bottom" key={`b${yard}`} style={{left:`${yard}%`}}>{shown}</span>; })}
      </div>
      <div className="end-zone right"><Image unoptimized width={64} height={64} src={logoUrl(home)} alt="" /></div>
      <div className="scrimmage-line" style={{left:position(ownYard)}}><div className={`on-field-possession team-${scenario.possession_team.toLowerCase()}`}><Image unoptimized width={64} height={64} src={logoUrl(scenario.possession_team)} alt={`${scenario.possession_team} possession`} /></div></div>
      <div className="first-down-line" style={{left:position(firstDownYard)}} />
    </div>
    <div className="field-legend"><span><i className="blue" />Line of scrimmage</span><span><i className="red" />Line to gain</span><small>{scenario.possession_team} moving left to right</small></div>
  </div>;
}

function ResultBars({ decision, detailed = false }: { decision: Decision; detailed?: boolean }) {
  const usesMargin = decision.decision_objective === "halftime_margin";
  return <div className="result-block"><div className="metric-label">{usesMargin ? "Expected halftime margin" : "Expected win probability"}</div><div className="result-bars">{decision.actions.map(a =>
    <div className={`result-row ${a.action === decision.recommendation ? "winner" : ""} ${detailed ? "has-details" : ""}`} key={a.action} tabIndex={detailed ? 0 : undefined}>
      <div><span>{labels[a.action]}</span><strong>{usesMargin && a.expected_halftime_margin !== null ? `${a.expected_halftime_margin >= 0 ? "+" : ""}${a.expected_halftime_margin.toFixed(2)} pts` : `${(a.expected_win_probability * 100).toFixed(1)}%`} <small>{usesMargin ? `· ${(a.expected_win_probability * 100).toFixed(1)}% WP` : "WP"}</small></strong></div>
      {!usesMargin && <div className="bar"><i style={{ width: `${a.expected_win_probability * 100}%` }} /></div>}
      {a.action === "go" && decision.timeout_after_conversion_recommended && decision.timeout_after_conversion_wp_gain !== null && <div className="timeout-flag">Call timeout after a conversion <strong>+{(decision.timeout_after_conversion_wp_gain * 100).toFixed(1)}% WP</strong></div>}
      {detailed && <div className="outcome-popover" role="tooltip">
        <div className="popover-head"><strong>{labels[a.action]}</strong><span>{usesMargin ? "Halftime margin in points" : "Win probability"}</span></div>
      <div className="outcome-columns"><span>Possibility</span><span>Probability</span><span>{usesMargin ? "Margin" : "Resulting WP"}</span><span>Contribution</span></div>
        {a.outcomes.map(outcome => <div className="outcome-detail" key={outcome.outcome}>
          <span>{outcomeLabel(outcome.outcome)}</span>
          <span>{(outcome.probability * 100).toFixed(1)}%</span>
          <span>{usesMargin ? outcome.resulting_halftime_margin?.toFixed(2) ?? "—" : `${(outcome.resulting_win_probability * 100).toFixed(1)}%`}</span>
          <span>{usesMargin ? (outcome.resulting_halftime_margin == null ? "—" : (outcome.probability * outcome.resulting_halftime_margin).toFixed(2)) : (outcome.probability * outcome.resulting_win_probability * 100).toFixed(1)}</span>
        </div>)}
        <div className="popover-total"><span>{usesMargin ? "Expected halftime margin" : "Expected win probability"}</span><strong>{usesMargin ? `${a.expected_halftime_margin?.toFixed(2)} pts` : `${(a.expected_win_probability * 100).toFixed(1)}%`}</strong></div>
      </div>}
    </div>)}</div></div>;
}

async function drawScenario(query: string, signal?: AbortSignal): Promise<Scenario> {
  const suffix = query ? `&${query}` : "";
  const r = await fetch(`${API}/scenarios/random?season_from=2018&season_to=2025${suffix}`, { signal });
  if (!r.ok) throw new Error("Could not load a historical situation.");
  return r.json();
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
      const drawn = await drawScenario(query);
      setScenario(drawn);
      if (drawn.possession_timeouts === 0 && runoffMode === "timeout") setRunoffMode("long");
    } catch { setError("No situation loaded. Try again or broaden the filters."); }
    finally { setLoading(false); }
  }
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    drawScenario("", signal)
      .then(drawn => { if (!signal.aborted) setScenario(drawn); })
      .catch(() => { if (!signal.aborted) setError("Could not load a historical situation."); })
      .finally(() => { if (!signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);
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
    } catch (e) { setGuess(null); setError(e instanceof Error ? e.message : "Evaluation failed."); }
    finally { setLoading(false); }
  }
  const scorePercent = score.total ? Math.round((score.right / score.total) * 100) : 0;
  return <section className="mode-layout">
    <div className="panel game-panel">
      <div className="panel-head"><div><h2>Your call</h2></div><div className="score">{scorePercent}<small>% · {score.right}/{score.total}</small></div></div>
      {loading && !scenario ? <div className="empty-state">Drawing a situation…</div> : scenario && <>
        <GameField scenario={scenario} />
        <div className="choice-grid">{(["go", "field_goal", "punt"] as ActionName[]).map(action =>
          <button type="button" key={action} disabled={!!guess || loading} onClick={() => choose(action)} className={guess === action ? "selected" : ""}>{labels[action]}</button>)}</div>
        {loading && guess ? <CalculationLoader /> : decision && <div className={`reveal ${lockedCorrect ? "correct" : "incorrect"}`}>
          <span>{lockedCorrect ? "Matched the model" : "Different call"}</span>
          <h3>Recommendation: {labels[decision.recommendation]}</h3>
          <p className="hover-hint game-hint">Hover or focus on an option to inspect its outcome branches.</p>
          <ResultBars decision={decision} detailed />
          <button type="button" className="next" onClick={() => void next()}>Next situation →</button>
        </div>}
      </>}
      {error && <p className="error">{error}</p>}
    </div>
    <div className="game-sidebar">
      <aside className="panel explainer">
        <h3>Rules</h3>
        <p>Each round presents a real NFL fourth down. Choose whether to go for it, kick a field goal, or punt.</p>
        <p>Your score is the percentage of your calls that match the model’s recommendation.</p>
        <p><strong>Q1 and Q2</strong> · The model picks the call with the highest expected point differential at halftime.</p>
        <p><strong>Q3 and Q4</strong> · The model picks the call with the highest chance of winning.</p>
      </aside>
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
    if (params.has("model_recommendation")) {
      if (Number(values.get("season_to")) < 2025) {
        setPage(null); setError("Recommendation filters cover 2025 only. Include 2025 or clear the recommendation filter.");
        setLoading(false); return;
      }
      params.set("season_from", "2025");
    }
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
          <div className="filter-group"><button type="button">2025 model picks <span>⌄</span></button><div className="group-options check-options model-options"><span>2025 only · default clock runoff</span>{(["go","field_goal","punt"] as ActionName[]).map(action => <label className="check" key={action}><input name="model_recommendation" type="checkbox" value={action} />{labels[action]}</label>)}</div></div>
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
    if (quarterSeconds < 1 || quarterSeconds > 900) {
      setError("Enter a quarter clock between 0:01 and 15:00."); setLoading(false); return;
    }
    if (Math.abs(offenseScore - defenseScore) > 50) {
      setError("The model supports score differences up to 50 points."); setLoading(false); return;
    }
    if (Number(values.get("ydstogo")) > 100 - Number(values.get("own_yard"))) {
      setError("Yards to go cannot exceed the distance to the goal line."); setLoading(false); return;
    }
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
        <label>Yards from own goal line<input name="own_yard" type="number" min="1" max="99" step="0.5" defaultValue="45" required onChange={event => setBuilderOwnYard(Number(event.target.value))} /></label>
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
      <h2>Comparing fourth down decisions</h2>
      <p>The engine compares going for it, kicking a field goal, and punting from the same game situation. In Q1 and Q2, it recommends the action with the highest expected point differential at halftime. In Q3 and Q4, it recommends the action with the highest probability of winning.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">01 / The calculation</span><h2>Calculating a recommendation</h2></div>
      <div className="pipeline" aria-label="How a fourth down recommendation is calculated">
        <div><b>1</b><strong>Evaluate each action</strong><p>Go for it, kick a field goal, or punt.</p></div>
        <i>→</i>
        <div><b>2</b><strong>Estimate outcomes</strong><p>The action model assigns a probability to each possible result.</p></div>
        <i>→</i>
        <div><b>3</b><strong>Update the game</strong><p>Each result produces a new score, clock, possession, and field position.</p></div>
        <i>→</i>
        <div><b>4</b><strong>Compare values</strong><p>Multiply each value by its probability, then add the results for each action.</p></div>
      </div>
      <div className="guide-equation"><span>For each action</span><strong>Expected value = sum of (outcome probability × value of the resulting situation)</strong></div>
      <p className="guide-note">For example, suppose a field goal has an 80% chance of leaving the offense ahead by 3 at halftime and a 20% chance of leaving it tied. Its expected halftime margin is 0.80 × 3 + 0.20 × 0 = +2.4 points. The engine compares that value with the expected margins for going for it and punting.</p>
    </div>

    <div className="guide-section-head guide-standalone"><span className="kicker">02 / Action models</span><h2>Estimating the possible outcomes</h2></div>
    <div className="guide-grid action-grid">
      <div className="guide-action-stack">
        <article className="panel guide-card"><span className="action-chip go">Go for it</span><h3>Multinomial logistic regression</h3><p>The model estimates the probabilities of a failed conversion, a first down without a touchdown, and a touchdown. Multinomial logistic regression gives each outcome a score based on the game situation. A softmax function converts the three scores into probabilities that sum to one.</p>
          <p>With one or two yards to go, the engine uses a separate regression trained on short attempts. On longer attempts, it uses a regression trained on all distances. This lets field position and the game clock carry different weights on short attempts.</p>
          <p>On fourth and goal, every successful conversion counts as a touchdown. Otherwise, the engine represents a successful conversion without a touchdown as a gain of three yards or half a yard beyond the marker, whichever is farther. A failed attempt gives the opponent the ball at the original line of scrimmage.</p></article>
        <article className="panel guide-card"><span className="action-chip punt">Punt</span><h3>Multiclass CatBoost</h3>
          <p>A 45-yard net punt from the kicking team&apos;s own 20 leaves the opponent at its 35. From midfield, the same gain would pin the opponent at its 5. With less field to work with, a touchback becomes a bigger concern. I tested boosted decision trees because they can learn how the chances of each outcome change across different parts of the field.</p>
          <p>For unblocked punts, the model predicts a touchback, a return touchdown, a recovery by the kicking team, or one of eight starting positions for the receiving team. Those positions cover its own 1–5, 6–10, 11–15, 16–20, 21–30, 31–40, or 41–50 yard line, plus the opponent&apos;s half.</p>
          <p>The engine uses the middle of each range to build the next game state, rounding down when needed. For example, 21–30 becomes the 25-yard line. For punts that leave the receiving team across midfield, it uses the opponent&apos;s 44.</p></article>
      </div>
      <article className="panel guide-card">
        <span className="action-chip field_goal">Field goal</span>
        <h3>Distance curve and kicker adjustment</h3>
        <p>The model starts with a league make probability based on kick distance. Logistic regression fits a cubic spline: one smooth curve with pieces spanning 18–27, 27–33, 33–38, 38–44, 44–49, and 49–57 yards. The boundaries come from the training distances. Above 57 yards, a separate rule reduces the 57-yard probability in a straight line to zero at 70 yards.</p>
        <p>For an unblocked kick, the model adjusts the league estimate for the kicker&apos;s overall accuracy and long distance accuracy.</p>
        <div className="guide-formula" role="math" aria-label="Kicker make probability equals sigmoid of baseline probability log odds plus the general kicker adjustment plus the distance weighted long kick adjustment.">
          <span>p<sub>make | unblocked</sub>(d, k) = σ(logit(p<sub>base</sub>(d)) + α<sub>k</sub> + w<sub>long</sub>(d)β<sub>k</sub>)</span>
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
        <p>Logit converts a probability to log odds. After the model adds the kicker adjustments, the sigmoid function σ converts the result back to a probability.</p>
        <p>The kicker&apos;s makes and misses are compared with the difficulty of those attempts. Bayesian prior estimates centered on league average limit how far the kicker adjustments move with little data. For an unknown kicker, both kicker adjustments are zero.</p>
        <p>The engine reserves 1.8% of the probability for blocks. It splits the remaining 98.2% between makes and misses. A make adds three points. A miss gives the defense the ball at the kick spot or its own 20, whichever is farther upfield. Five blocked kick outcomes represent defensive gains of zero or fewer yards, 1–10, 11–20, 21–40, or 41 or more.</p>
      </article>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">03 / Game state transitions</span><h2>Updating the game state</h2></div>
      <p className="guide-lead">On fourth and two at the opponent&apos;s 35, a three-yard gain gives the offense first and ten at the 32. A failed attempt with no gain gives the opponent first and ten at its own 35. The engine also accounts for time used by the play, clock runoff, timeouts, and the two minute warning. A touchdown can lead to an extra point and a kickoff, each with its own possible outcomes.</p>
      <p className="guide-note">The value models take the perspective of the team with the ball. After a turnover, a predicted halftime lead of 3 for the opponent means a margin of −3 for the original offense. In the second half, a 70% chance of winning for the opponent means 30% for the original offense.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">04 / State value models</span><h2>Win probability and halftime margin</h2></div>
      <div className="guide-grid detail-grid">
        <article className="guide-value-card"><span>Quarters 1 and 2</span><h3>Expected halftime margin</h3>
          <p>One Ridge regression uses both quarters to predict the point differential at halftime. Ridge limits the size of the fitted coefficients, which helps when inputs such as game clock and half clock are closely related.</p>
          <p>First-half win probabilities are shown for comparison. Only the expected halftime margin determines the call.</p></article>
        <article className="guide-value-card"><span>Quarters 3 and 4</span><h3>Win probability</h3>
          <p>Both quarters use logistic regression with L2 regularization. Fitting them separately lets the same lead and field position carry different weights in each quarter. The Q4 model also multiplies the score differential by the time remaining.</p>
          <p>For example, a seven point lead with ten seconds left has a different effect on win probability than the same lead with ten minutes left. The interaction lets the model account for that difference.</p></article>
      </div>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">05 / Model objective</span><h2>Why the objective changes at halftime</h2></div>
      <p className="guide-lead">Early in the game, I use the expected halftime lead to compare decisions in points. On the last play of a game, a team down four needs a touchdown. A risky play might give it the best chance to score while also increasing the chance of an interception returned for a touchdown. Losing by four or eleven has the same value to the team. That makes win probability a better fit for this decision.</p>
      <p className="guide-lead">I chose halftime as a consistent cutoff. In a replay of 2024 and 2025 fourth downs, the margin model matched coaches more often in Q2 (72.6% versus 69.2%) and less often in Q1 (54.2% versus 56.0%). Those seasons contributed to model fitting. These figures describe agreement with coaches. We only observe the outcome of the play each team actually chose.</p>
    </div>

    <div className="panel guide-section">
      <div className="guide-section-head"><span className="kicker">06 / Model inputs</span><h2>Features used by the models</h2></div>
      <ul className="feature-list">
        <li><strong>Pregame spread and point total.</strong> The spread is expressed from the team with the ball&apos;s perspective. Both inputs are used by the go, win probability, and halftime margin models.</li>
        <li><strong>Yards-to-go category.</strong> The go model uses exact yards to go and a category of 1–5, 6–9, or 10+ yards. The categories let the regression capture changes between distance ranges.</li>
        <li><strong>Scoring-state index.</strong> A tie is 0. Margins of 1–3, 4–8, 9–11, and 12–15 points become 1, 2, 3, and 4. Larger margins are divided by 3.5. Leads are positive and deficits negative. The win probability models use this value.</li>
        <li><strong>Score × game time.</strong> The fourth-quarter win probability model uses score difference multiplied by game seconds remaining.</li>
        <li><strong>Score and field position × time to halftime.</strong> The halftime margin model uses both interactions with seconds remaining in the half.</li>
        <li><strong>Field position for conversion attempts.</strong> The go model treats every spot in the offense&apos;s own half as midfield. Inside the opponent&apos;s half, it uses the actual distance to the goal line.</li>
      </ul>
    </div>
    <div className="panel guide-section evaluation">
      <div className="guide-section-head"><span className="kicker">07 / Validation</span><h2>Model evaluation</h2></div>
      <p>I compared the models on later seasons using the same plays for each candidate within a comparison. Lower scores are better. Log loss penalizes assigning a low probability to the observed outcome. Root mean squared error measures prediction error in points.</p>
      <dl>
        <dt>Go for it</dt><dd>On 2024 and 2025 attempts, adding the short-yardage regression reduced log loss from 0.763 to 0.759. The improvement was small.</dd>
        <dt>Field goal</dt><dd>The league distance curve predicted an average make rate of 83.5% across 2,263 unblocked kicks in 2024 and 2025. Kickers made 86.5%. This comparison measures the curve before individual kicker adjustments.</dd>
        <dt>Punt</dt><dd>I trained on earlier seasons and evaluated each year from 2020 through 2025. CatBoost had the lowest mean log loss at 1.7182, compared with 1.7257 for XGBoost and 1.7257 for logistic regression. CatBoost beat XGBoost in all six seasons and logistic regression in five.</dd>
        <dt>Halftime margin</dt><dd>In 2023, Ridge had a root mean squared error of 7.49 points, compared with 7.54 for XGBoost and 8.21 for using the current margin alone.</dd>
        <dt>Win probability</dt><dd>Across all quarters in 2024 and 2025, adding the scoring index alongside the raw point differential changed log loss from 0.4478 to 0.4476. The two approaches performed nearly identically.</dd>
      </dl>
      <p>These results come from individual experiments before the final models were fitted through 2025. Only one action is observed per play. We can measure how well the models predict those outcomes, but we cannot count how often an alternative call would have won the game.</p>
      <a href="https://github.com/Jakebohane24/fourth-down-decision-model/tree/main/reports">View the evaluation reports on GitHub</a>
    </div>
  </section>;
}

export default function Home() {
  const [mode, setMode] = useState<"game" | "explorer" | "builder" | "guide">("game");
  return <main>
    <header className="hero"><h1>Fourth Down Decision Lab</h1>
      <nav><button className={mode === "game" ? "active" : ""} onClick={() => setMode("game")}>Decision game</button><button className={mode === "explorer" ? "active" : ""} onClick={() => setMode("explorer")}>Scenario explorer</button><button className={mode === "builder" ? "active" : ""} onClick={() => setMode("builder")}>Scenario builder</button><button className={mode === "guide" ? "active" : ""} onClick={() => setMode("guide")}>How it works</button></nav>
    </header>
    {mode === "game" ? <GuessGame /> : mode === "explorer" ? <Explorer /> : mode === "builder" ? <ScenarioBuilder /> : <ModelGuide />}
    <footer><span>Jake Bohane · <a href="https://github.com/Jakebohane24/fourth-down-decision-model">GitHub</a></span><span>Play data from <a href="https://github.com/nflverse/nflverse-data">nflverse</a> · 2016–2025</span></footer>
  </main>;
}
