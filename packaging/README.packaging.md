# Reforge 1.2.0 - Windows packaging

Download: [Reforge-Setup-1.2.0.exe](https://github.com/R0U5/Reforge/releases/download/v1.2.0/Reforge-Setup-1.2.0.exe)

## Summary

- Stack: Python ML/GPU LoRA fine-tuning pipeline with a browser UI. The installer does not freeze torch; it stages the source and uses `packaging/bootstrap.ps1` to create an isolated `.venv` on first run.
- Launcher: `packaging/bootstrap.cmd` runs `bootstrap.ps1` with `-ExecutionPolicy Bypass` for that file only, creates/repairs the venv, installs torch 2.9.1 (CUDA when `nvidia-smi` is present, CPU-only otherwise), installs `reforge[emoji]` and the base dependencies, verifies imports, and runs the CLI or web UI. `--version` prints the installed version; `--NoLaunch` prepares the environment only.
- Installer: Inno Setup 6.x, per-user install under `%LOCALAPPDATA%\Programs\Reforge`, no elevation, real uninstaller, same AppId for upgrades, `%APPDATA%` data preserved. `%LOCALAPPDATA%\Reforge\logs` is left alone; the app environment and program files are removed with the install.
- Validation: static checks pass here; the real Inno compile and full Windows install/upgrade/uninstall matrix are pending on the Windows host, so status is `build-draft`. Clean-VM has not been run; call it out when the matrix lands.
- Must supply: a code-signing certificate if you want to remove the SmartScreen warning; otherwise ship unsigned with this note. The repo has no real icon, so a 512px wordmark is used; approve it or send a 512+ PNG to swap. Network is required for torch/transformers/datasets and model weights; the tool itself is local.

## First run / GPU

- First launch of `bootstrap.cmd` creates `.venv` in the install dir, installs `torch==2.9.1` from the CUDA 12.6 wheel when `nvidia-smi` is present (CPU wheel otherwise), installs `reforge[emoji]`, verifies imports, then launches the web UI. No arguments starts `reforge webui`; arguments pass through to `python -m reforge`.
- Pass `-Cpu` to force CPU-only. The venv is inside the install dir and is removed by uninstall.
- First launch is heavy (torch + TRL/datasets/pandas/accelerate); expect several minutes cold, longer on a slow connection. This is expected bootstrap behavior, not a failed install.
- `%LOCALAPPDATA%\Reforge\logs\bootstrap.log` records the bootstrap; `%APPDATA%` and that log folder are not removed by uninstall.

## SmartScreen / unsigned note

This installer is not code-signed (unless a signing certificate is supplied). Windows may show "Windows protected your PC" or a SmartScreen warning. If you trust the source, choose "More info" -> "Run anyway".

## Verify the download

```powershell
Get-FileHash .\Reforge-Setup-1.2.0.exe -Algorithm SHA256
```

Compare with `SHA256SUMS.txt` published with the release. The hash must match exactly. Installer hashes vary between builds by design (`builtUtc` and Inno timestamps); always verify against the exact `SHA256SUMS.txt`.

## Install / upgrade / uninstall

- Per-user install to `%LOCALAPPDATA%\Programs\Reforge` (no UAC prompt).
- In-place upgrade keeps the same AppId, rewrites `version.json`, and replaces program files.
- Remove from Settings -> Apps -> Installed apps. `%APPDATA%` and `%LOCALAPPDATA%\Reforge\logs` are preserved.
- Start Menu entry always created; Desktop shortcut optional (unchecked task).
- Launch from Start Menu, Desktop shortcut (if selected), or `packaging\bootstrap.cmd`.

## Logs and diagnostics

Logs: `%LOCALAPPDATA%\Reforge\logs\bootstrap.log`.

Run the installed `bootstrap.cmd --version` to verify the environment/entry point (exit 0 = OK).

## Requirements

Windows 10/11 x64. No developer tools or user-installed Python are required for normal use: the bootstrap finds Python 3.10+ and installs Python 3.12 via winget if absent. Network is required on first run for Python/torch/transformers/datasets and model weights. GPU acceleration is optional; CPU works.

## Development launcher

The repo's source remains the development entry point (`pip install -e .`, `reforge ...`). The packaged build uses `bootstrap.cmd` so end users do not need a pre-configured Python environment.