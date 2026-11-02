{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  name = "churn-service-env";
  
  packages = [
    pkgs.python313
    pkgs.python313Packages.pip
    pkgs.python313Packages.virtualenv
    pkgs.gcc          # Required if any package needs to compile C extensions
    pkgs.zlib         # Common dependency for data science packages
    pkgs.git
  ];

  shellHook = ''
    echo "🚀 NixOS environment ready. Python version: $(python --version)"
    echo "💡 Run 'virtualenv .venv' and 'source .venv/bin/activate' to begin."
  '';
}