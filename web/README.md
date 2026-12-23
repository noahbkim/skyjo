# Skyjo for friends

The web app serves a two-player Skyjo table, private group standings and an owner console. The CP13 opponent uses 512 visits, zero action temperature and native C++ search and inference. Both players' moves, round scores, seat assignment and exact opponent identity are recorded. A resignation counts as a loss in the standings and is marked separately in the research export. Ties receive half a win.

## Prepare the opponent

Build the native extension and generate the lightweight web export from the bundled CP13 checkpoint before building the image, running the web tests, or grading replays. Run these commands from the repository root.

```sh
uv run --locked python native_backend/build.py
uv run --locked python -m web.export_opponent web/model/cp13.npz
```

The exporter checks the weights, search settings and reference predictions against the original release. The generated file stays local. The runtime image uses the export without PyTorch.

## Run the container

From the repository root, build the image on a machine with more memory than the production host. Use a new tag for each release.

```sh
docker build --platform linux/amd64 -f web/Dockerfile -t localhost/skyjo-web:local .
docker volume create skyjo-data
docker run --rm --stop-signal=SIGINT -p 127.0.0.1:8080:8080 --memory=256m --memory-swap=256m \
  -v skyjo-data:/data --env-file /path/to/skyjo.env \
  -e SKYJO_BIND=0.0.0.0 localhost/skyjo-web:local
```

Create a private environment file (mode 0600) with `SKYJO_ORIGIN=http://127.0.0.1:8080` for local use, and independent high-entropy values for `SKYJO_INVITE` and `SKYJO_OWNER`. Generate each secret with `openssl rand -hex 32`. Use `https://skyjo.urolyi.com` for the deployed origin. Set the external URL exactly, with no trailing slash. Use a separate volume for test games.

Send friends the origin followed by `/#invite=<SKYJO_INVITE>`. The join form reads the invite from the URL fragment. Enter a display name once and a private cookie remembers the player in that browser. On a new device or after losing the cookie, reopen the group invite and enter the same display name to resume the active game and keep the existing record. Anyone with the shared invite can rejoin under a known name, so share it with friends you trust to use their own names.

The owner console is at `/admin`. It lists games and provides reversible exclusion, individual replay downloads, and a JSON summary of eligible results. Use the terminal app's replay viewer for a downloaded recording.

## Player statistics

From the repository root, use the local project environment with the native extension built. This command refreshes the private owner exports and grades them locally with the released CP13:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m web.player_stats --sync --workers 4
```

The live refresh uses `SKYJO_OWNER` or the local `.runs/hosted-web/production-access.json`. Omit `--sync` to analyze the last export. To use your own directory of downloaded replay JSON files, pass it as the positional argument. The default output directory, `.runs/hosted-web/outputs/player-stats/`, contains per-player tables for each decision type in `report.md`, full-precision results in `report.json`, and cached per-game grades. A changed replay, including an undo, gets graded again. `--output` changes the destination.

- **Point differential** is CP13's charged points minus the human's. Positive favors the human. The game average uses finished games. The round average includes scored rounds from finished, resigned and active games.
- **Search agreement** is the percentage of recorded human decisions equivalent to CP13's most-visited move at the site's 512-visit setting. Each decision-type table gives the number of contributing games and decisions.
- **Average win-chance loss** is the mean positive advantage of the recommended move over the played move, in percentage points per decision. Agreement contributes zero. On disagreements, each action gets the same 256-visit search budget from the public position. `--branch-visits` changes that budget. The **signed gap** retains negative values when this second comparison favors the human. Both use full-game win credit with ties worth half.

The report includes committed human decisions on the retained replay line and excludes hidden games and the Codex account. Players encounter different positions, and small samples can produce large swings in the averages.

The brackets in each table are approximate, pointwise 95% confidence intervals from 10,000 whole-game bootstrap samples. For each metric, the report samples contributing games with replacement and recomputes the ratio of totals, preserving the weight of each decision or scored round. Individual rows sample a player's own games. The pooled row samples across players' games. CP13 grades stay fixed. An interval is omitted when fewer than two games contribute or the per-game values all agree.

## Runtime and tests

The browser plays the AI's public moves in order from the same response that commits the turn. The next move becomes available as soon as the final card appears, while its caption and highlight are still visible. The last AI turn stays available on the table when the human draws or takes a card. The reveal tracker shows each player's completed turns without a reveal. A flip or replacement of a face-down card resets that player's count. A 21st consecutive turn without a reveal gives the other player one final turn.

Each player has two undos per game. Undo restores the position before the most recent human decision, including a draw or take, and reverses any AI reply to that decision. Future random choices use fresh server-generated randomness. A card already in hand at the restored position keeps its value. The remaining allowance carries across rounds and browser sessions. Players can undo a round-ending decision until they deal the next round. Finishing or resigning locks the result. Owner exports include the number of undos used.

The HTTP process serves the public board and enforces ownership and revision checks. Drawing from the deck or taking the discard leaves the human with another decision. The HTTP process commits those actions immediately, even when the AI worker is busy. A separately spawned process owns the model and handles moves that can require an AI reply, with space for two waiting players. A full queue returns HTTP 503 before a move takes effect. Idle games use SQLite storage. The game snapshot, RNG state, replay segment and result are committed together.

[Prepare the opponent](#prepare-the-opponent) first. Runtime dependencies for HTTP tests are in `web/requirements.txt`.

```sh
PYTHONPATH=web:src:. .venv/bin/python -m pytest -q web/tests
```

## Deployment on micro-personal

The host runs Debian, Apache, and a single root-owned Podman service with its application process running as UID 14567. Build the Linux image off-host. Transfer with `docker save localhost/skyjo-web:cp13-v12-keep-flip | gzip -1 | ssh <vm> 'sudo podman load'`. The environment files and data directory survive image replacements.

1. Point the Cloudflare A record for `skyjo.urolyi.com` to the VM. Check it after a VM stop and start. Prefer DNS-only so friends connect directly to Apache over HTTPS. If using the Cloudflare proxy, select Full (strict) and retain the valid origin certificate. The VM's inbound firewall tag allows ports 80 and 443.
2. Install Podman and Certbot. To bootstrap a fresh host, install `deploy/apache-bootstrap.conf` as `/etc/apache2/sites-available/skyjo.conf`, create `/var/lib/skyjo-acme`, enable the site, and reload Apache. Obtain the certificate with `certbot certonly --webroot -w /var/lib/skyjo-acme -d skyjo.urolyi.com`.
3. Copy `web/deploy/` to the server and run `sudo ./install-host.sh` from that directory. The script installs the game and backup units and the TLS virtual host. Use `/etc/skyjo/service.env` for the two secrets, public origin, `SKYJO_BEHIND_APACHE=1`, `PORT=8840` and `SKYJO_BIND=127.0.0.1`. Set `SKYJO_DB=/data/game.sqlite3`. In `/etc/skyjo/release.env`, set `SKYJO_IMAGE=localhost/skyjo-web:cp13-v12-keep-flip`. Keep the configuration directory owner-only.
4. Run `sudo systemctl enable --now skyjo`. For an image update, load the new tag, change `release.env` and restart the service. Retain the previous image tag for rollback. Check `sudo journalctl -u skyjo` and `sudo podman stats --no-stream skyjo-web`.
5. Use a private same-region Cloud Storage bucket for off-machine backups. The VM service account needs a write-capable access scope and object creation permission on this bucket. Set `SKYJO_BACKUP_BUCKET` in `/etc/skyjo/backup.env`. Run `sudo systemctl enable --now skyjo-backup.timer` and `sudo systemctl start skyjo-backup.service`.

The backup job takes a consistent snapshot, compresses it, and creates `skyjo/YYYY/MM/DD/game.sqlite3.gz` in the configured bucket. A retry preserves the first successful daily copy. To inspect a restore, download the object, decompress it to a fresh directory, and check `PRAGMA integrity_check` with SQLite. For a production restore, stop the game service, preserve the current database and any WAL/SHM sidecars together, install the recovered database in a clean data directory owned by UID 14567, then restart. The database contains player session hashes and private replay state; restrict access to backups.
