# Releasing stem-splitter-core

1. Prepare a PR that updates the package version in `Cargo.toml` and `Cargo.lock`
   and adds a matching `## [X.Y.Z]` section to `CHANGELOG.md`. The release
   workflow uses that section as the GitHub release notes.
2. Check the PR's Linux, macOS, and Windows CI results. Run
   `cargo publish --dry-run --locked` from a clean checkout using the toolchain
   pinned in the release workflow. A dry run does not upload the crate.
3. Merge the PR, then create and push the annotated `vX.Y.Z` tag on that merged
   commit. The tag workflow tests, validates the version and notes, and uses
   the repository's `CARGO_REGISTRY_TOKEN` to publish the crate before creating
   the GitHub release.
4. Confirm that the matching version appears on
   [crates.io](https://crates.io/crates/stem-splitter-core) before updating
   downstream dependencies. GitHub releases do not automatically include
   compiled CLI binaries or update external package repositories.

If a publish job fails, check the registry for the exact version before
retrying. If the registry already accepted it, do not publish that version
again. Verify that it matches the tagged source. If no GitHub release exists,
run the following in Bash from a checkout of that tag:

```bash
version=1.3.0  # Set this to the version that was already published.
notes=$(scripts/release-notes.sh CHANGELOG.md "$version") &&
  printf '%s\n' "$notes" | gh release create "v$version" --verify-tag \
    --title "Release v$version" --notes-file -
```

If the crate is absent, fix the underlying failure before retrying. Do not
move a published tag to different source.
