# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- Contracts shared by every part: point-in-time tables, panel, forecast, model, components and stored runs. A component is found by the name of its module, and the contract tests attack it as soon as its file exists.
- A walk-forward that cuts the panel at each fit and at each block, so a model never holds what came later.
- `quantlab run` and `quantlab search`: an experiment that is cut goes on where it was, one that is done is not repeated, and a run appears complete or does not appear.
- A sealed test period. Its origins need an open plan that names the experiment with the same settings.
- Downloads that are checked against a digest, go on after a cut and say nothing about who asks.
- Two reference models, one recurrent network, and a native GARCH kernel tested with AddressSanitizer and UBSan.
- An invented market with the traps of real data: a split, a dividend, a company that stops trading, a symbol that changes hands, a late arrival to the universe, a corrected macro figure, and notices and accounts filed in the evening. `quantlab demo` compares two models on it.
- Continuous integration, security checks and a release that can be rehearsed.
