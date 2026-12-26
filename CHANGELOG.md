# Changelog

## Unreleased

- The live page is easier to read and to use: darker links. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: `sign_flip_test` returned p = 0 when one block had a missing value. Missing blocks and plots are now left out everywhere.
- `sign_flip_test` works for any number of blocks: more than 20 use random sign changes and stay exact.
- `alpha` outside 0 to 1 (for example 95) gives a clear error.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
