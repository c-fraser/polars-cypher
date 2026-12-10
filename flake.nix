{
  description = "polars-cypher";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAll =
        f:
        nixpkgs.lib.genAttrs systems (
          s:
          f (
            import nixpkgs {
              system = s;
              overlays = [ rust-overlay.overlays.default ];
            }
          )
        );
      workspace = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package;
    in
    {
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            cargo
            rustc
            rustfmt
            clippy
            rust-analyzer
            just
            addlicense
            goreleaser
            nodejs
            git
          ];
          env.RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
        };
        # the declared minimum Rust version, so `just msrv` checks against it rather than the latest
        msrv = pkgs.mkShell {
          packages = [ pkgs.rust-bin.stable.${workspace.rust-version}.minimal ];
        };
      });

      packages = forAll (pkgs: {
        default = pkgs.rustPlatform.buildRustPackage {
          pname = "polars-cypher";
          version = workspace.version;
          src = self;
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "--package=polars-cypher-cli" ];
          # integration tests need docker to start neo4j containers
          doCheck = false;
          meta.mainProgram = "polars-cypher";
        };
      });
    };
}
