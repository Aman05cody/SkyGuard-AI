# Dashboard capture checklist

Capture the actual running Streamlit app (not a design preview). Use a desktop browser at approximately 1440 × 900 or larger and the dark theme. Keep the synthetic provenance caption visible. Avoid exposing private station IDs, tokens or unrelated browser tabs.

1. `screenshots/01-live-monitor.png`: Start Inject Spike, navigate to Live Monitor, and capture after the red marker appears. Show temperature, pressure, humidity and latency; use a full-page screenshot if needed.
2. `screenshots/02-alert-explanation.png`: Before switching scenarios, open Alerts and select the spike alert. Capture severity, confidence, explanation, top features and original/estimated values.
3. `screenshots/03-genuine-weather.png`: Play Heatwave in Demo Controls. Capture when green Genuine Event - Passed markers appear, with the scenario's fault count visible.

After saving the files, insert these relative Markdown image links in README.md:

```markdown
![Live weather monitoring](docs/screenshots/01-live-monitor.png)
![Explainable sensor fault alert](docs/screenshots/02-alert-explanation.png)
![Accepted synthetic extreme weather](docs/screenshots/03-genuine-weather.png)
```

Optional: capture Station Health with its actual score and maintenance recommendation. A calibration date must be recorded before displaying days since calibration; never invent one for a screenshot.
