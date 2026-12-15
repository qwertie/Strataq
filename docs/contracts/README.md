# contracts/

What the C++ engine and the app must agree on, written once. It depends on nothing.

- [requests.md](requests.md): the request-ID protocol that the server and an engine speak over the engine's standard
  input and output.
- [settings.md](settings.md): `--list-settings`, an engine's list of the settings it reads.
- [memory.md](memory.md): the labelled memory reports.

See [docs/ARCHITECTURE.md](../ARCHITECTURE.md) for the layers and [docs/REFACTOR_PLAN.md](../REFACTOR_PLAN.md)
for the steps.
