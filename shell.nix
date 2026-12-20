{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  name = "churn-service-env";
  
  packages = [
    pkgs.python313
    pkgs.python313Packages.pip
    pkgs.python313Packages.virtualenv
    pkgs.gcc
    pkgs.glibc
    pkgs.zlib
    pkgs.stdenv.cc.cc.lib
    pkgs.git
  ];

  shellHook = ''
    # Força o NixOS a encontrar as bibliotecas C++, C e zlib no Nix Store
    export LD_LIBRARY_PATH="${pkgs.zlib}/lib:${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.glibc}/lib:$LD_LIBRARY_PATH"
    
    echo "🚀 NixOS environment ready. Python version: $(python --version)"
    echo "🔗 LD_LIBRARY_PATH configurado para incluir zlib, libstdc++ e glibc."
    echo "💡 Caminho do zlib: ${pkgs.zlib}/lib"
  '';
}