"""
src/data/github_loader.py
─────────────────────────
Loads feature data (DAX, MQuery, Tables, Visuals) from the pbi_dataset repo.

Repo structure (actual):
  pipeline_output/
    repo_XXXXX/
      dax/             → _DAX_ALL.jsonl
      mquery/
        <project>/     → m_queries_raw.jsonl
      tables/          → tables_raw.jsonl
      visuals/
        <project>/     → visuals files
        _combined/     → visuals files
    <named-project>/   → same sub-structure

Strategy:
  1. Use GitHub API (recursive tree) to get ALL file paths in one call
  2. Classify each .jsonl file by feature type based on its folder name
     and filename pattern
  3. Download every matching file, merge all records of the same feature
     type into one combined JSONL saved to data/raw/

Feature classification rules:
  folder contains "dax"    → dax
  folder contains "mquery" → mquery
  folder contains "tables" → tables
  folder contains "visuals"→ visuals

Supports:
  - Public repos  : no token required
  - Private repos : set GITHUB_TOKEN environment variable
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import mlflow
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Feature type classification — maps folder name fragment → feature key
FEATURE_FOLDER_MAP: dict[str, str] = {
    "dax":     "dax",
    "mquery":  "mquery",
    "tables":  "tables",
    "visuals": "visuals",
}

# Only load files with these extensions
JSONL_EXTENSIONS = {".jsonl", ".jsonl"}
# Skip filenames that are clearly not training data
SKIP_FILENAMES = {"schema_map.json", "token_summary.json"}


class GitHubLoader:
    """
    Recursively discovers and downloads all JSONL feature files from a
    GitHub repository using the Git Trees API (single API call).

    Args:
        repo_url : Full GitHub repo URL e.g. https://github.com/org/repo
        branch   : Branch name (default: main)
        token    : GitHub PAT (or set GITHUB_TOKEN env var)
        base_path: Folder inside the repo to search under (e.g.
                   "new_pipeline_output_without_description/pipeline_output")
    """

    def __init__(
        self,
        repo_url: str,
        branch: str = "main",
        token: str | None = None,
        base_path: str = "",
    ) -> None:
        self.repo_url  = repo_url.rstrip("/")
        self.branch    = branch
        self.base_path = base_path.strip("/")
        self.token     = token or os.environ.get("GITHUB_TOKEN", "")

        self._headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
        if self.token:
            self._headers["Authorization"] = f"token {self.token}"
            logger.info("GitHub: authenticated with token")
        else:
            logger.info("GitHub: no token — public repo only (rate limit: 60 req/hr)")

        # Parse owner/repo from URL
        parts = self.repo_url.replace("https://github.com/", "").split("/")
        if len(parts) < 2:
            raise ValueError(f"Invalid GitHub repo URL: {repo_url}")
        self._owner = parts[0]
        self._repo  = parts[1]
        self._api_base  = f"https://api.github.com/repos/{self._owner}/{self._repo}"
        self._raw_base  = (
            f"https://raw.githubusercontent.com/{self._owner}/{self._repo}"
            f"/{self.branch}"
        )
        logger.info("Repo: %s/%s  branch: %s", self._owner, self._repo, self.branch)

    # ── GitHub API helpers ────────────────────────────────────────────────────

    def _api_get(self, url: str, params: dict | None = None) -> Any:
        """GET a GitHub API URL with retry on rate-limit."""
        for attempt in range(3):
            resp = requests.get(url, headers=self._headers,
                                params=params, timeout=30)
            if resp.status_code == 403 and "rate limit" in resp.text.lower():
                wait = 60 * (attempt + 1)
                logger.warning("GitHub rate limit hit — waiting %ds", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"GitHub API failed after retries: {url}")

    def _fetch_raw(self, repo_path: str) -> bytes | None:
        """Download a raw file from GitHub."""
        url = f"{self._raw_base}/{repo_path.lstrip('/')}"
        try:
            resp = requests.get(url, headers=self._headers, timeout=60)
            resp.raise_for_status()
            return resp.content
        except Exception as e:
            logger.error("Failed to fetch %s: %s", url, e)
            return None

    # ── Tree discovery ────────────────────────────────────────────────────────

    def _get_all_jsonl_paths(self) -> list[str]:
        """
        Use the GitHub recursive tree API to get ALL file paths under
        base_path in a single API call. Returns list of repo-relative paths
        for .jsonl files only.
        """
        logger.info("Fetching repo tree (recursive) — this may take a moment...")

        # Get the SHA for our base_path first
        if self.base_path:
            contents = self._api_get(
                f"{self._api_base}/contents/{self.base_path}",
                params={"ref": self.branch},
            )
            # If it's a directory, get its SHA via the commits/trees endpoint
            tree_url = f"{self._api_base}/git/trees/{self.branch}"
            tree     = self._api_get(tree_url, params={"recursive": "1"})
        else:
            tree = self._api_get(
                f"{self._api_base}/git/trees/{self.branch}",
                params={"recursive": "1"},
            )

        if tree.get("truncated"):
            logger.warning(
                "GitHub tree response truncated — repo may be too large. "
                "Some files may be missed."
            )

        all_paths: list[str] = []
        for item in tree.get("tree", []):
            if item.get("type") != "blob":
                continue
            path: str = item["path"]

            # Filter to our base_path
            if self.base_path and not path.startswith(self.base_path):
                continue

            # Only .jsonl files
            if not path.lower().endswith(".jsonl"):
                continue

            # Skip known non-training files
            fname = Path(path).name
            if fname in SKIP_FILENAMES:
                continue

            all_paths.append(path)

        logger.info(
            "Found %d .jsonl files under '%s'", len(all_paths), self.base_path
        )
        return all_paths

    # ── Feature classification ────────────────────────────────────────────────

    @staticmethod
    def _classify_path(repo_path: str) -> str | None:
        """
        Classify a repo file path into a feature type.
        Uses folder name matching — order matters (most specific first).

        Returns feature key ("dax", "mquery", "tables", "visuals") or None.
        """
        parts_lower = repo_path.lower().replace("\\", "/").split("/")
        for part in parts_lower:
            for folder_key, feature in FEATURE_FOLDER_MAP.items():
                if folder_key in part:
                    return feature
        return None

    # ── Main download method ──────────────────────────────────────────────────

    def download_all_features(self, output_dir: str) -> dict[str, str]:
        """
        Discover all JSONL files in the repo, classify by feature type,
        download and merge into per-feature JSONL files in output_dir.

        Returns dict: feature_name → local merged file path
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Step 1: discover all paths
        all_paths = self._get_all_jsonl_paths()
        if not all_paths:
            raise RuntimeError(
                f"No .jsonl files found under '{self.base_path}'. "
                "Check base_path in training_config.yaml."
            )

        # Step 2: classify into feature buckets
        buckets: dict[str, list[str]] = {
            "dax": [], "mquery": [], "tables": [], "visuals": []
        }
        unclassified: list[str] = []
        for path in all_paths:
            feature = self._classify_path(path)
            if feature and feature in buckets:
                buckets[feature].append(path)
            else:
                unclassified.append(path)

        for feat, paths in buckets.items():
            logger.info("  %-10s → %d files", feat, len(paths))
        if unclassified:
            logger.warning("  Unclassified: %d files (skipped)", len(unclassified))

        # Step 3: download + merge each feature bucket
        stats: dict[str, Any] = {
            "total_files":    0,
            "total_records":  0,
            "failed_files":   0,
            "per_feature":    {},
        }
        downloaded: dict[str, str] = {}

        for feature, paths in buckets.items():
            if not paths:
                logger.warning("No files found for feature: %s", feature)
                continue

            out_path   = Path(output_dir) / f"{feature}.jsonl"
            feat_stats = {"files": 0, "records": 0, "failed": 0}

            with open(out_path, "w", encoding="utf-8") as out_f:
                for repo_path in tqdm(paths, desc=f"  {feature}", leave=False):
                    content = self._fetch_raw(repo_path)
                    if content is None:
                        feat_stats["failed"] += 1
                        stats["failed_files"] += 1
                        continue

                    text  = content.decode("utf-8", errors="replace")
                    lines = [l.strip() for l in text.splitlines() if l.strip()]

                    valid_count = 0
                    for line in lines:
                        try:
                            record = json.loads(line)
                            # Tag with source path for traceability
                            if isinstance(record, dict):
                                record.setdefault("_source",     feature)
                                record.setdefault("_repo_path",  repo_path)
                                record.setdefault("project_id",
                                    _extract_project_id(repo_path))
                                record.setdefault("task_type", feature)
                            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                            valid_count += 1
                        except json.JSONDecodeError:
                            pass

                    if valid_count > 0:
                        feat_stats["files"]   += 1
                        feat_stats["records"] += valid_count
                        stats["total_files"]   += 1
                        stats["total_records"] += valid_count
                    else:
                        feat_stats["failed"] += 1
                        stats["failed_files"] += 1

            if feat_stats["records"] > 0:
                downloaded[feature] = str(out_path)
                logger.info(
                    "  ✓ %-10s %4d files | %6d records → %s",
                    feature, feat_stats["files"], feat_stats["records"], out_path,
                )
            else:
                logger.warning("  ✗ %s: 0 valid records — skipping", feature)

            stats["per_feature"][feature] = feat_stats

        logger.info(
            "Download complete | %d total records from %d files | %d failed",
            stats["total_records"], stats["total_files"], stats["failed_files"],
        )

        # Log to MLflow
        try:
            mlflow.log_param("github_repo",         self.repo_url)
            mlflow.log_param("github_branch",        self.branch)
            mlflow.log_param("github_base_path",     self.base_path)
            mlflow.log_metric("data/total_records",  stats["total_records"])
            mlflow.log_metric("data/total_files",    stats["total_files"])
            mlflow.log_metric("data/failed_files",   stats["failed_files"])
            for feat, fs in stats["per_feature"].items():
                mlflow.log_metric(f"data/{feat}_files",   fs["files"])
                mlflow.log_metric(f"data/{feat}_records", fs["records"])
        except Exception as e:
            logger.warning("MLflow logging error (non-fatal): %s", e)

        return downloaded


def _extract_project_id(repo_path: str) -> str:
    """
    Extract a stable project ID from the repo path.
    e.g. pipeline_output/repo_11450/dax/_DAX_ALL.jsonl → repo_11450
    """
    parts = repo_path.replace("\\", "/").split("/")
    for part in parts:
        if part.startswith("repo_") or (part and part[0].isupper()):
            return part
    return parts[-2] if len(parts) >= 2 else "unknown"


# ── Public entry point ────────────────────────────────────────────────────────

def load_features(
    cfg: dict,
    output_dir: str,
) -> dict[str, str]:
    """
    High-level loader: GitHub (recursive crawl) or local, per config.
    Returns dict: feature_name → local merged JSONL file path.
    """
    github_cfg = cfg.get("data", {}).get("github", {})
    local_cfg  = cfg.get("data", {}).get("local", {})

    if github_cfg.get("enabled", False):
        logger.info(
            "Loading features from GitHub (recursive): %s",
            github_cfg.get("repo_url"),
        )
        loader = GitHubLoader(
            repo_url  = github_cfg["repo_url"],
            branch    = github_cfg.get("branch", "main"),
            base_path = github_cfg.get("base_path", ""),
        )
        paths = loader.download_all_features(output_dir=output_dir)
        if not paths:
            raise RuntimeError(
                "GitHub download returned no files. "
                "Check GITHUB_TOKEN, repo URL, and base_path in training_config.yaml."
            )
        return paths

    else:
        # Local fallback
        raw_dir = local_cfg.get("raw_dir", "data/raw")
        logger.info("Loading features from local directory: %s", raw_dir)
        paths: dict[str, str] = {}
        for name in ("dax", "mquery", "tables", "visuals"):
            p = Path(raw_dir) / f"{name}.jsonl"
            if p.exists():
                paths[name] = str(p)
                logger.info("  Found: %s (%d records)", p, sum(1 for _ in open(p)))
            else:
                logger.warning("  Not found: %s", p)
        if not paths:
            raise FileNotFoundError(
                f"No feature JSONL files found in {raw_dir}. "
                "Expected: dax.jsonl, mquery.jsonl, tables.jsonl, visuals.jsonl"
            )
        return paths