# ModelReplay local Admin Portal

## Start

Use a trusted Windows account on this computer. The local launcher creates a one-use session and opens Chrome automatically. There is no extra admin passphrase or public registration.

From PowerShell in this project folder, run:

```powershell
.\.venv\Scripts\python.exe .\run_admin_local.py
```

You can also double-click `Start Admin Portal.cmd` in this folder. The separate Streamlit dashboard is at [http://localhost:8766/](http://localhost:8766/). The browser opens it through the launcher. Opening the address directly in a different browser session does not grant access.

The launcher starts two loopback-only services bound to `127.0.0.1`. Port 8765 starts and checks the private browser session. Port 8766 serves the Streamlit dashboard. Neither service should be proxied, forwarded, or publicly deployed. If ModelReplay uses `MODELREPLAY_ARTIFACT_DIR`, set the same absolute data directory in the launcher's environment.

## Stop

Select **Sign out** in the dashboard, close its Chrome window, and press **Ctrl+C** in the launcher terminal. Sessions expire after 15 minutes of inactivity. Restart the launcher to open a new session.

## Recorded information and scope

The dashboard reads the existing SQLite database and uploaded CSV files. It shows user IDs, usernames, registration and last sign-in dates, uploaded file metadata and original rows, validation summaries, model performance, and saved experiment results. It does not display account credentials or open model binaries. It cannot edit accounts or files, train models, or rerun experiments.

The portal trusts the current computer account during local launch. The launcher signs in the regular Chrome profile so other tabs in that profile can open the local dashboard during the active session. Anyone with access to this account or its unlocked browser can view it until sign-out or session expiry. A future remote version requires a separate administrator account and server-side role checks before deployment.
