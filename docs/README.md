# Dashboard screenshots

Two captures are checked in from the running Streamlit app at 1440 px:

- `app-overview.png` — region forecast tab: KPIs, history, four-week outlook.
- `app-national.png` — national overview: 17-region risk table and bar chart.
- `app-run-model.png` — live inference tab: what-if inputs and model badge.

Refresh them after UI changes:

1. Run the pipeline and the app from the repository root:

   ```bash
   make all
   make app
   ```

2. Capture at a desktop width of about 1440 px, with the default region and
   horizon 1:
   - `docs/app-overview.png`
   - `docs/app-national.png` (National overview tab)
3. Use only the aggregate regional data already in `data/`; do not include
   personal or patient information.
4. Keep the filenames stable so the README links do not break.
