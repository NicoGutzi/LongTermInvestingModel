# Where we stand

Updated 2026-12-30. Replace this text at the end of a session, never append. History is in `git log`.

## Done

- The project runs on the laptop and on the training PC, including the GPU.
- Unit tests, `tools/verify.sh` and a check on GitHub for every pull request.

## Next

Finish milestone 0 in [roadmap.md](roadmap.md): the first full data download with a FRED key on the
training PC, then `docker compose run --rm data_checks`.

## Open

- The training PC still has a database from 2025. It has not been started with the new Compose file.
- The open questions in [decisions.md](decisions.md) are needed for milestones 1, 2 and 6.

## Watch out

- PostgreSQL keeps the user and password from its first start. If the old database rejects the login,
  the values in `.env` have changed since then. Do not delete the volume without asking the owner.
- No training result is valid yet, see [known-issues.md](known-issues.md).
