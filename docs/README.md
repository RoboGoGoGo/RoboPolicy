# RoboPolicy documentation

- [Choose a learning method](training-base.md): Compare imitation, offline reinforcement learning and interaction-learning paths.
- [Online reinforcement learning](online-learning.md): Train SAC/HER with native simulator rewards and resumable state.
- [World-model learning](physics-learning.md): Train TD-MPC2 through physical interaction and retain independent evaluation.
- [Find and load datasets](public-data.md): Inspect and download public data without installing the simulation application.
- [Fine-tune a model](finetuning.md): Adapt a downloaded native checkpoint with explicit data and runtime requirements.
- [Understand adaptation](context-adaptation.md): Distinguish context use, parameter updates and acquisition of a new skill.
- [Run the Lift reference](reference-experiment.md): Follow the state-based imitation-learning-to-simulation reference experiment.
- [Use robomimic](robomimic.md): Train and export native robomimic manipulation checkpoints.
- [Train and evaluate on LIBERO](libero.md): Use language-conditioned demonstrations and native simulator evaluation.
- [Adapt π0.5 on LIBERO](pi05-libero.md): Fine-tune the public action expert and test the resulting bound release.
- [Export learning artifacts](data-formats.md): Understand datasets, training state, inference releases and result records.
- [Publish model releases](publishing.md): Organize immutable weights, model cards and checkpoint-bound evidence.

## Website documentation export

`site.json` selects the public guides and their navigation for robogogogo.com.
The authoritative Markdown stays in this repository; the website imports a
pinned, checksummed snapshot and displays the package version and source revision.
Historical validation reports are separate from the main documentation export.
