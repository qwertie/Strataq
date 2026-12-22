# contracts/

What the C++ engine and the app must agree on, written once. It depends on nothing.

- [protocol.md](protocol.md): what the server and an engine say to each other over the engine's standard input and
  output, and how fast the engine answers.
- [settings.md](settings.md): `--list-settings`, an engine's list of the settings it reads.
- [memory.md](memory.md): the memory report.

See [docs/ARCHITECTURE.md](../ARCHITECTURE.md) for the layers and [docs/REFACTOR_PLAN.md](../REFACTOR_PLAN.md)
for the steps.
