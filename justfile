version := `grep -m1 '^version' Cargo.toml | cut -d '"' -f2`
license_dirs := 'polars-cypher/src polars-cypher/tests polars-cypher-cli/src'

# print the version of the project
version:
    @echo '{{ version }}'

# remove build related files
clean:
    cargo clean
    rm -rf ./dist ./result

# upgrade the project dependencies and the nix inputs
upgrade:
    cargo update
    nix flake update

# format the project source files and add license headers
format:
    addlicense -c 'c-fraser' -l apache -y '2026' {{ license_dirs }}
    cargo fmt --all

# check the formatting and license headers, then run clippy and rustdoc on the source files
lint:
    addlicense -check -c 'c-fraser' -l apache -y '2026' {{ license_dirs }}
    cargo fmt --all --check
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo clippy -p polars-cypher --all-targets -- -D warnings
    RUSTDOCFLAGS='-D warnings' cargo doc -p polars-cypher --no-deps --all-features

# run the unit and integration tests (requires docker)
test:
    cargo test --workspace --all-features

# check that the libraries and CLI build with the declared minimum Rust version
msrv:
    nix develop .#msrv -c cargo check --workspace --locked

# build the release binary
build: lint test
    cargo build --release

# serve the docs site on http://localhost:3000
docs:
    npx --yes docsify-cli serve .
