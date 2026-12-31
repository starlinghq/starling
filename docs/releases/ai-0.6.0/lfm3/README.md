# LFM3 upstream review for 0.6.0

From the repository root with model-pipeline installed, compare the exact Hub revisions from
[the scheduled run](https://github.com/starlinghq/starling/actions/runs/52305184665) and today's default branches.
This reads file listings only. The checks preserve both the pin and verified revision. Gate statuses in the
comparison are the manifest baseline and unrun candidate, never a promotion. A new tracked revision returns 1,
an incomplete observation returns 2. Use `--responses FILE` for the upstream detector's offline response format.

```sh
python3 tools/ci/review-lfm3.py --scheduled >scheduled.json
python3 tools/ci/review-lfm3.py >live.json
```


The [scheduled replay](scheduled.json) compares immutable Hub listings from
[run 52305184665](https://github.com/starlinghq/starling/actions/runs/52305184665) against both manifest
sources. The [follow-up](live.json) captures the later checkpoint head. Each returned 1 for tracked drift.
Both scheduled sources changed the locked template. The current checkpoint also changes config.json
and removes Python code. The export still has the same graph blobs. Its README, Python configuration and
tokenizer_config.json changes are outside the lock. [Template digests](templates.log) show the two pinned
templates were identical, while the scheduled checkpoint and export differ from each other and from the pins.
No upstream Python or template code ran.

Keep both asset pins and the verified revision. The 28 pinned Lfm3ChatTemplateTests passed. These development
checks do not satisfy G0/G1/G2/G3/G6. The Experimental profile has no adopted protected reference. Review
the template and configuration changes and obtain approval before any separate revalidation or pin update.

For offline review run the following commands from the repository root. Each input keeps the checkpoint at its
pin and varies the export listing. The first two use recorded Hub blob IDs, including the older metadata-only
revision e90558fd. Both return 1 because neither matches the currently recorded known revision. The metadata
case has no affected gates. The third input simulates an unavailable listing and returns 2 with discovery
incomplete. Compare the manifest digest before and after the runs.

```sh
for input in docs/releases/ai-0.6.0/lfm3/*.input.json; do
    python3 tools/ci/review-lfm3.py --responses "$input"
done
```
