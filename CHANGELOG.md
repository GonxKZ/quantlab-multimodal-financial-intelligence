# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- Contracts shared by every part: point-in-time tables, panel, forecast, model, components and stored runs.
- A walk-forward that cuts the panel at each fit and at each block, so a model never holds what came later.
- Two reference models, one recurrent network and a native GARCH kernel, tested with AddressSanitizer and UBSan.
- An invented market with the traps of real data, and `quantlab demo` on top of it.
- Continuous integration, security checks and a release that can be rehearsed.
