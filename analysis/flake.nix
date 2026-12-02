# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
#
# Development shell: `nix develop`, or `direnv allow` with the .envrc next to
# this file. The Python packages come from nixpkgs, so their versions differ
# from pylock.toml; uv in the shell reproduces the reference environment
# (see README.md).
{
  description = "Analysis code of the NV-NIR-ODMR dataset";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = {nixpkgs, ...}: let
    systems = [
      "x86_64-linux"
      "aarch64-linux"
      "x86_64-darwin"
      "aarch64-darwin"
    ];
    forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
  in {
    devShells = forAllSystems (pkgs: {
      default = pkgs.mkShell {
        packages = [
          (pkgs.python3.withPackages (ps: [
            ps.numpy
            ps.scipy
            ps.matplotlib
            ps.lmfit
            ps.pytest
          ]))
          pkgs.ruff
          pkgs.uv
        ];
        # uv uses the Python of this shell instead of downloading one.
        env =
          {
            UV_PYTHON = "${pkgs.python3}/bin/python3";
            UV_PYTHON_DOWNLOADS = "never";
          }
          # The manylinux wheels that uv installs expect libstdc++ and zlib at
          # the usual places, which NixOS does not have.
          // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
            ];
          };
      };
    });
  };
}
