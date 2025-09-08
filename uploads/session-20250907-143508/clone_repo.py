#!/usr/bin/env python3
"""
clone_repo.py — clone or update a Git repository from a clone URL.

Usage:
  python clone_repo.py --url <clone-url> [--dest <path>] [--branch <name>] [--depth <n>]
                       [--token <PAT>] [--token-user <name>] [--ssh-key <path>]
                       [--update] [--quiet]

Examples:
  python clone_repo.py --url https://github.com/user/repo.git --dest ./repo
  python clone_repo.py --url git@github.com:user/repo.git --branch main --depth 1
  python clone_repo.py --url https://gitlab.com/acme/api.git --token $GITLAB_PAT --update
  python clone_repo.py --url https://github.com/org/private.git --token $GITHUB_PAT --token-user git

Notes:
- --token injection works only with HTTPS URLs. For SSH URLs, use --ssh-key.
- --token-user is optional. Some providers accept just TOKEN@host; others require USER:TOKEN@host.
  If unsure for GitHub, try --token-user git. For GitLab, try --token-user oauth2.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

def parse_repo_name(url: str) -> str:
    """
    Derive repository directory name from a clone URL.
    Handles HTTPS/HTTP, ssh://, and scp-like SSH (git@host:owner/repo.git).
    """
    # ssh:// scheme or http(s)://
    if url.startswith(("http://", "https://", "ssh://")):
        parts = urlsplit(url)
        path = parts.path
        # For ssh://, path often starts with /owner/repo.git
        name = os.path.basename(path.rstrip("/"))
        if name.endswith(".git"):
            name = name[:-4]
        return name or "repo"
    # scp-like: user@host:owner/repo.git
    m = re.match(r"^[^@]+@[^:]+:(.+)$", url)
    if m:
        tail = m.group(1).rstrip("/")
        name = os.path.basename(tail)
        if name.endswith(".git"):
            name = name[:-4]
        return name or "repo"
    # Fallback
    base = os.path.basename(url.rstrip("/"))
    return base[:-4] if base.endswith(".git") else (base or "repo")

def inject_token_into_https(url: str, token: str, token_user: Optional[str]) -> str:
    """
    Insert a personal access token into an HTTPS URL.
    - Without token_user: https://TOKEN@host/owner/repo.git
    - With token_user:    https://USER:TOKEN@host/owner/repo.git
    """
    if not url.startswith(("http://", "https://")):
        return url  # no-op for non-HTTPS
    parts = urlsplit(url)
    # Rebuild netloc with credentials
    if token_user:
        creds = f"{token_user}:{token}@"
    else:
        creds = f"{token}@"
    hostport = parts.hostname or ""
    if parts.port:
        hostport += f":{parts.port}"
    netloc = creds + hostport
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

def run_git(args, cwd: Optional[str] = None, env: Optional[dict] = None, quiet: bool = False):
    cmd = ["git"] + list(args)
    try:
        if quiet:
            res = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
            return res.stdout
        else:
            subprocess.run(cmd, cwd=cwd, env=env, check=True)
            return ""
    except subprocess.CalledProcessError as exc:
        out = getattr(exc, "stdout", "")
        if out:
            eprint(out.rstrip())
        eprint(f"Command failed: {shlex.join(cmd)} (exit {exc.returncode})")
        sys.exit(exc.returncode)

def ensure_git_available():
    try:
        subprocess.run(["git", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception:
        eprint("Error: 'git' not found in PATH. Please install Git and try again.")
        sys.exit(1)

def is_git_repo(path: str) -> bool:
    return os.path.isdir(os.path.join(path, ".git"))

def last_commit_line(path: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", path, "log", "-1", "--pretty=format:%h %s"],
            text=True
        ).strip()
    except Exception:
        return ""

def main(argv=None):
    p = argparse.ArgumentParser(description="Clone or update a Git repository from a clone URL.")
    p.add_argument("--url", required=True, help="Git clone URL (HTTPS or SSH).")
    p.add_argument("--dest", help="Destination directory (defaults to repo name).")
    p.add_argument("--branch", help="Checkout only this branch.")
    p.add_argument("--depth", type=int, help="Shallow clone depth (e.g., 1).")
    p.add_argument("--token", help="Personal access token for HTTPS private repos.")
    p.add_argument("--token-user", help="Optional username to prefix the token (USER:TOKEN).")
    p.add_argument("--ssh-key", help="SSH private key to use (sets GIT_SSH_COMMAND).")
    p.add_argument("--update", action="store_true", help="If dest exists and is a git repo, fetch/pull instead of failing.")
    p.add_argument("--quiet", action="store_true", help="Less output.")
    args = p.parse_args(argv)

    ensure_git_available()

    url = args.url
    if args.token:
        if url.startswith(("http://", "https://")):
            url = inject_token_into_https(url, args.token, args.token_user)
        else:
            if not args.quiet:
                eprint("Note: --token is ignored for SSH URLs. Use --ssh-key instead.")

    dest = args.dest or parse_repo_name(url)

    # Prepare environment (SSH key support)
    env = os.environ.copy()
    if args.ssh_key:
        # IdentitiesOnly avoids other keys interfering
        env["GIT_SSH_COMMAND"] = f'ssh -i "{args.ssh_key}" -o IdentitiesOnly=yes'

    # Build clone arguments
    clone_args = ["clone"]
    if args.depth:
        clone_args += ["--depth", str(args.depth)]
    if args.branch:
        clone_args += ["--branch", args.branch, "--single-branch"]
    if args.quiet:
        clone_args += ["-q"]
    clone_args += [url, dest]

    # Perform clone or update
    if is_git_repo(dest):
        if args.update:
            if not args.quiet:
                print(f"Updating existing repo at {dest}...")
            run_git(["-C", dest, "fetch", "--all", "--prune"], env=env, quiet=args.quiet)
            if args.branch:
                run_git(["-C", dest, "checkout", args.branch], env=env, quiet=args.quiet)
            run_git(["-C", dest, "pull", "--ff-only"], env=env, quiet=args.quiet)
        else:
            eprint(f"Error: '{dest}' already exists and is a git repo. Use --update to pull.")
            sys.exit(1)
    else:
        if os.path.isdir(dest) and not is_git_repo(dest):
            eprint(f"Error: Destination '{dest}' exists but is not a Git repository.")
            sys.exit(1)
        if not args.quiet:
            print(f"Cloning {url} -> {dest}")
        run_git(clone_args, env=env, quiet=args.quiet)

    # Show the checked-out commit
    if not args.quiet:
        line = last_commit_line(dest)
        if line:
            print(f"Checked out at {line}")

if __name__ == "__main__":
    main()
