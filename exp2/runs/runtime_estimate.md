# Runtime estimate, French 12 confirmatory run (1 CPU thread, this machine)

Measured (no French model was run):
| run | d | lambdas | s / decision (decisions) | forecasts s / decision |
|---|---|---|---|---|
| synthetic smoke (smoke_resume/A) | 12 | 0.5 only | 0.232 (300) | 0.038 |
| synthetic smoke (front) | 12 | 11 for non-tuned | ~0.71 (70, incl. start-up) | - |
| Yahoo replication (real data) | 9 | 11 for non-tuned | 0.664 (1,191) | 0.028 |
| Exp 1 real (reference) | 9 | 11, 7 models | ~0.42 (1,191) | - |

French 12: 3,783 decisions (loader check), 12 assets.
- `RUN_FRONT=False`: 3,783 × (0.23 to 0.30 + 0.04) s ≈ **17 to 22 min**
- `RUN_FRONT=True`: 3,783 × (0.7 to 0.9 + 0.04) s ≈ **47 to 60 min** (the HV bootstrap adds 1 to 3 min)
French 30 (d = 30, not measured): expect roughly 2 to 3 times the French-12 time.
Checkpoint every 200 decisions; a killed run resumes with the same command.
