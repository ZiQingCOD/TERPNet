# Running the experiments

Use [the replication guide](../REPRODUCE.md) for the paired feature diagnostic, full training,
statistical analysis and synchronized latency. No training job starts from a listing command.

```bash
python experiments/queue.py --list --only main rapm gate order --seeds 0 1
```

Old queue outputs can have a variant name inconsistent with the training configuration.
Keep them separate. The current queue checks the saved configuration, uses a new output
location, propagates training errors, and validates the checkpoint architecture on evaluation.
