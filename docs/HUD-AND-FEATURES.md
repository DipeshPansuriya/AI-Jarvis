# HUD & advanced features (2026-12-19)

Source: Dipesh's reference images (JARVIS/Stark HUD) + browser research
(skillsui Jarvis UI guides, GAIA features, OpenJarvis roadmap, Neo4j NAMS).

## 1. Design rules (recognisable, still usable)

From the Jarvis UI design guides:

- Cyan light on near-black glass; cyan is the main light source, not decoration.
- Hairline 1px frames instead of filled cards and heavy shadows.
- Chamfered corners (45 degree cut) instead of large radii.
- Radial gauges, segmented rings and tick rulers for instruments.
- Monospace for numbers and coded labels (tabular figures everywhere).
- Warning colours held back: amber/red only for alerts and blockers.
- Glow on lines and small fills only; never on every panel and heading.
- Boot animation plays once, short; never on every page switch.
- Strip the styling test: the layout must still make sense with flat colours.
- Readability beats film accuracy: body text >= 12px equivalent, contrast checked
  in both themes.

## 2. Screen model

| Screen | Job | Data |
|---|---|---|
| Command Center | voice state, system health, today's counts, telemetry | dashboard_data, system_info |
| Workspace | to-do by project, project status by phase, blockers, milestones, brain/memory | tasks, ledger, memory |
| Projects & Team | project cards, roster, live agents, activity | team_bridge, teams, agents |
| Memory graph | entity graph, recall speed, ask-memory | memory_graph |
| Agents & Skills | skills, MCP, plugins, evals | skills, mcp_client, agent_eval |
| Settings | appearance (HUD/clean), voice, devices, privacy | settings |

Each screen: one primary question answered at a glance, then drill-down.

## 3. Feature backlog

| # | Feature | What it does | Module | Priority |
|---|---|---|---|---|
| F-01 | Goal -> roadmap | one-line goal becomes milestones + tasks, progress tracked | goals.py | HIGH |
| F-02 | Command palette | Cmd+K fuzzy actions: navigate, assign, add task, ask memory | ui/palette.py | HIGH |
| F-03 | Memory graph console | nodes/edges from memory+facts, stats, ask-memory | memory_graph.py | HIGH |
| F-04 | NL workflows + triggers | event -> condition -> allowlisted action, with run history | triggers.py | HIGH |
| F-05 | Trace & eval panel | run traces, routing, recall, latency, cost | agent_eval, trace | MED |
| F-06 | Model routing | small model classify, big model generate; latency budget | pipeline | MED |
| F-07 | Plugin manifest + registry | install/enable/disable, unpinned warning, signed skills | skills, mcp_client | MED |
| F-08 | Document generation | PDF/DOCX/HTML from a conversation | new | MED |
| F-09 | Proactive briefings | morning brief, blockers digest, next-up | proactive | MED |
| F-10 | Energy/latency budgets | per-task cost caps, battery-aware routing | new | LOW |
| F-11 | Federated memory | multi-device sync of memory | new | LOW |

## 4. Phases

- H1 (running): HUD palette + widgets + Command Center + page registry.
- H2: Projects & Team page, Workspace page, Memory graph console page.
- H3: F-01 goals, F-02 palette, F-04 triggers wired into the UI.
- Rules: every feature flag-gated and reversible, tests first, no network in
  tests, no new dependencies, one owner per lane.
