# Animation learner pilot

This kit prepares a moderated pilot of convolution, KV-cache growth,
quantization, and asynchronous timing in the actual book chapters. It does not
contain student findings. Agent review and browser QA are not participant data.

Each learner makes an initial prediction, inspects an assigned first view,
answers a transfer question, and then inspects the other view. The last response
asks for a causal explanation and specific points of clarity or confusion.
Responses remain local to the browser until the learner downloads a JSON file.
The page saves drafts locally and can resume the same study snapshot after a
reload. A new snapshot uses a separate storage key. No responses are uploaded.

## Build and run

From the repository root, use an existing successful Binder HTML build:

```sh
python3 books/_prototypes/vol1-web-animations/learner-study/build.py \
  --build-root books/_build/parallel/RUN_ID \
  --site-origin http://127.0.0.1:8882
python3 -m http.server 8882 --directory books
```

Open `http://127.0.0.1:8882/_build/animation-learner-study/index.html`.
The server origin must serve the **books directory containing the build**.
For a build in another worktree, pass its absolute path and set `--output` to
that worktree’s `books/_build/animation-learner-study`. The default origin is
local; a remote participant cannot access another computer’s loopback address.
Before a remote session, arrange an accessible preview and rebuild the kit
with that origin. Do not publish or send invitations without approval.

The builder reuses the catalog’s successful-job chapter resolver. It verifies
the selected source snapshots, canonical-art markers, and linked runtime bytes
against the current registry and assets before writing the page. The build’s
Git snapshot must still be available; if it has been removed, create a new
build. Exported responses identify the task text, view order, chapter build,
chapter hashes, and runtime hashes used for the session.

## Run the pilot

Read [the facilitator guide](facilitator.md) before recruiting participants.
Use the eight schedules as balanced assignments, not as a powered experiment.
Do not substitute generated responses for learners. Keep response files and
observer notes outside tracked source; an ignored `books/_build` directory is
suitable for local work. Review any response text before sharing it.

After actual sessions, score explanations against the guide, identify repeated
misconceptions and control failures, and revise the smallest responsible part
of the animation. Recheck the original figure and surrounding prose when a
revision changes an object, assumption, value, or conclusion. Rebuild and
repeat the affected browser and mechanism checks before integration.
