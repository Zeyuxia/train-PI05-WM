# train-PI05-WM

Clean PI0.5 LatentCorr + WM code snapshot for RoboTwin training and evaluation.

This repository keeps source code and small configs only. Large artifacts such as PI0.5 weights, EVAC/WM checkpoints, RoboTwin data, processed hdf5 files, latent caches, failure tables, logs, and videos should live under `/data` or another artifact store.

Start here:

- Migration / bootstrap guide: `docs/PI05_ROBOTWIN_MIGRATION.md`
- Environment reproduction guide: `docs/PI05_ENVIRONMENT_REPRODUCTION.md`
- Main PI0.5 LatentCorr code: `policy/PI05_LatentCorr`
- Local OpenPI fork: `policy/pi05`
- WM/EVAC source: `external/EVAC_new`
- RoboTwin environment code: `envs`

Typical workflow:

```bash
cd policy/PI05_LatentCorr
bash setup_uv_env.sh
bash fix_transformers_replace.sh
bash fix_evac_deps.sh
```

Then prepare processed data/norm stats, generate failure tables, generate latent caches, train Stage1, and evaluate, following `docs/PI05_ROBOTWIN_MIGRATION.md`.
