# GUI meta-job progress

Stand: 2026-12-06

## Ziel

Ein normaler OmniOpt-Job aus der GUI kann als **Inner Job** in einen Meta-Job
gepackt werden. Der äußere OmniOpt-Lauf optimiert ausgewählte OmniOpt-Parameter
("Meta-Parameter") und startet für jeden äußeren Trial den normalen Inner Job.
Der Meta-Job bleibt ein normaler OmniOpt-Lauf mit Zusatzdaten; es gibt dafür
keine eigene `auto_optimizer.php`-Seite.

Neue Anforderung: Wenn Live-Share aktiv ist, schreiben Meta-Jobs ihre Daten in
das **normale Share**. Dort werden die vorhandenen Visualisierungen weiter
genutzt und zusätzliche Tabs für Meta-Optimizer-Daten angeboten. Die
Meta-Daten sollen wie normale Job-Daten aussehen, nur mit Zusatzinfos.

## Offene Arbeiten

- [x] GUI-Schaltfläche "Wrap as meta-job" und blauer Rahmen um den Inner Job.
- [x] Separater Runner `.tools/omniopt_param_meta` (nicht `create_meta_optimizer`).
- [x] JSON-Download und kopierbarer Befehl im GUI.
- [x] Seeds: Standard 5 PRNG-Seeds, Komma-Liste, Seed-Zahl/PRNG.
- [x] Runner-Selbsttest und `.tests/test_omniopt_param_meta`.
- [x] Normales Live-Share für Meta-Jobs aktivieren.
  - [x] Äußeren OmniOpt-Lauf mit `--live_share` starten, wenn der normale
        Live-Share-Schalter gesetzt ist.
  - [x] Inneren Trials kein eigenes Live-Share geben; nur der äußere Meta-Job
        wird geteilt.
  - [x] Meta-Trial-Daten während des Laufs in den normalen Run-Ordner schreiben.
  - [x] Am Ende Zusammenfassung (`meta_optimizer_meta.json`,
        `meta_job_summary.json`, `meta_trials.csv`) in den Run-Ordner legen.
- [x] Share-Integration ohne eigene AUTO/Meta-Seite.
  - [x] Tab "Meta optimizer" mit Zusammenfassung, bestem Inner-Ergebnis und
        Trial-Tabelle.
  - [x] Tab "Meta trials" über die vorhandene CSV-Tabellentechnik.
  - [x] Live-Version und Upload berücksichtigen Meta-Dateien und
        `meta_trials/*.json`.
  - [x] Meta-Tabs in der Share-Navigation gruppieren.
- [x] Tests für Share-Integration und Meta-Trial-Dateien ergänzen.
- [x] Doku: Meta-Job, Live-Share und Share-Tabs beschreiben.
- [ ] Statische Checks: `flake8`, `ruff`, `bandit`, Python-Tests, PHP/JS soweit
      in der Sandbox möglich.
- [ ] Host-Validierung: Browser, PHP-Syntax, echter Ax-Lauf, echtes Live-Share.

## Aktueller Stand / Entscheidungen

- `meta_trials.csv` bekommt feste Spalten: Zeit, Signatur, Score,
  Inner-Completed, Inner-Laufzeit, `inner_best_*`, `param_*`, Run-Ordner,
  Status und Exit-Code. Damit funktioniert die vorhandene CSV-Tabellentechnik.
  Die normalen Outer-Ergebnisse nutzen weiterhin alle vorhandenen
  Visualisierungen (Landscape, Scatter, Pareto, Statistiken usw.).
- Zusätzlich schreibt jeder Worker ein kleines `meta_trials/trial_*.json`.
  Das vermeidet Schreibkonflikte bei parallelen Trials und dient als
  vollständige Quelle für die Zusammenfassung.
- Der äußere OmniOpt-Run behält seine normalen `results.csv`-Daten. Die
  vorhandenen Ergebnis-, Scatter-, Pareto- und Statistik-Tabs bleiben nutzbar.
- `meta_optimizer_meta.json` und `meta_job_summary.json` liegen im äußeren
  Run-Ordner und werden dadurch vom normalen Share mitgenommen.
- Die Share-Integration liest nur kleine JSON-Dateien mit Größenlimit und
  escaped alle Ausgaben.
