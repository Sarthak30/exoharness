from __future__ import annotations

import shutil
import subprocess

SERVERS = {
    "python": {"bin": "pyright-langserver", "install": ["npm", "install", "-g", "pyright"]},
    "typescript": {"bin": "typescript-language-server",
                   "install": ["npm", "install", "-g", "typescript-language-server", "typescript"]},
    "javascript": {"bin": "typescript-language-server",
                   "install": ["npm", "install", "-g", "typescript-language-server", "typescript"]},
    "go": {"bin": "gopls", "install": ["go", "install", "golang.org/x/tools/gopls@latest"]},
    "rust": {"bin": "rust-analyzer", "install": ["rustup", "component", "add", "rust-analyzer"]},
    "c": {"bin": "clangd", "install": None},
    "cpp": {"bin": "clangd", "install": None},
}


class LSPUnavailable(RuntimeError):
    pass


def ensure_server(lang: str, auto_install: bool = True) -> str:
    spec = SERVERS.get(lang)
    if not spec:
        raise LSPUnavailable(f"no language server mapping for {lang!r}")
    path = shutil.which(spec["bin"])
    if path:
        return path
    if not auto_install or not spec["install"]:
        raise LSPUnavailable(f"{spec['bin']} missing and cannot auto-install for {lang!r}")
    subprocess.run(spec["install"], check=True, capture_output=True, text=True, timeout=600)
    path = shutil.which(spec["bin"])
    if not path:
        raise LSPUnavailable(f"installed {spec['bin']} but not on PATH")
    return path
