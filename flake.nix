{
  description = "sam2plus: SAM2 segmentation core (subpatching, postprocessing, typed requests and results)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        # dev shell on 3.12; the package supports 3.11 too (the LS backend image)
        python = pkgs.python312;
      in {
        devShells.default = pkgs.mkShell {
          packages = [
            python
            pkgs.git
            pkgs.uv
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];

          # The trailing /run/opengl-driver/lib exposes the NVIDIA driver's
          # libcuda.so so the CUDA torch wheel finds the GPU on NixOS.
          LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ]}:/run/opengl-driver/lib";


          # The venv is derived state: `uv sync` (re)creates it to match pyproject.toml
          # and uv.lock on every entry, and is a no-op when nothing changed.
          # Use uv, not pip, in this venv. To start clean: rm -rf .venv && nix develop
          shellHook = ''
            export UV_PYTHON=${python}/bin/python
            export UV_PYTHON_DOWNLOADS=never  # uv-downloaded interpreters break on NixOS
            # first entry downloads several GB of CUDA wheels into uv's shared cache
            uv sync --extra model
            source .venv/bin/activate
            echo "sam2plus dev shell (Python $(python --version 2>&1 | cut -d' ' -f2))"
          '';
        };
      }
    );
}
