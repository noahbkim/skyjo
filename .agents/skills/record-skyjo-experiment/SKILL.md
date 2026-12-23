---
name: record-skyjo-experiment
description: Maintain the Skyjo experiment index when registering, launching, monitoring, resuming, handing off, or reporting a study or diagnostic.
---

# Record a Skyjo experiment

Use the research checkout that owns the [index](../../../docs/experiment-index/README.md). Search the topic pages for the run directory and scientific question. Update the same dated bullet across retries and stage changes. The [finding convention](../../../docs/experiments.md#recording-a-finding) gives the format.

**At registration or launch**, record the question, comparator, and planned endpoint. Link the plan and, once available, the status receipt. Start the text after the bold headline with `Proposed.`, `Queued.`, or `In progress.` according to the evidence.

**While managing the run**, edit the entry when a meaningful stage finishes, the protocol changes, or work stops or resumes. Keep routine counts and logs in the receipt. For a background handoff, leave the current stage and tell the receiving session where the final result will appear.

**When starting or resuming experiment work**, find outstanding entries with this search.

```sh
rg -n -g '!README.md' '\*\* (Queued|In progress|Awaiting analysis)\.' docs/experiment-index/
```

Read their linked receipts and reconcile entries that have changed. If local evidence is unavailable, preserve the last verified state. A terminal receipt with the endpoint analysis still outstanding gets `Awaiting analysis.` and a link to the receipt.

**Before reporting a finished study**, replace the provisional text with the measured result, uncertainty, and the decision it supports or leaves open. Link the final report and verify its comparator and completed sample. For a stopped, cancelled, or failed run, give the reason and the usable evidence, including completed versus planned work when known. A one-off diagnostic can go straight from measurement to finding.

Reread the edited line and check that its links resolve. Update the landing page only if a result changes a headline conclusion.
