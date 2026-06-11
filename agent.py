"""
PR Review Agent — Microsoft Portfolio Project
Stack: AutoGen 0.4 + GitHub Models (free) / Azure OpenAI (final)

Run:
  python agent.py --pr sample_prs/sample.diff                        # from local file
  python agent.py --url https://github.com/owner/repo/pull/42         # from GitHub URL
  python agent.py --url https://github.com/owner/repo/pull/42 --post-comment  # review + post comment
  python agent.py --text "diff --git a/..."                           # inline text
"""

import os
import re
import sys
import asyncio
import argparse
from datetime import datetime
from dotenv import load_dotenv
import requests

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()


# ── LLM Client ──────────────────────────────────────────────────────────────

def validate_token():
    """Check that GITHUB_TOKEN is set and looks valid."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("❌ GITHUB_TOKEN not found.")
        print("   1. Get a token at: https://github.com/settings/tokens/new")
        print("   2. Add it to your .env file: GITHUB_TOKEN=ghp_your_token")
        sys.exit(1)
    if token == "your_github_token_here":
        print("❌ GITHUB_TOKEN is still the placeholder value.")
        print("   Replace it in .env with your actual token from:")
        print("   https://github.com/settings/tokens/new")
        sys.exit(1)
    if token.strip() != token:
        print("⚠️  Warning: GITHUB_TOKEN has leading/trailing spaces. Trimming.")
        os.environ["GITHUB_TOKEN"] = token.strip()
    return os.environ["GITHUB_TOKEN"]


def get_client():
    """Create OpenAI-compatible client pointing to GitHub Models (free tier).
    Swap to AzureOpenAIChatCompletionClient for production."""
    token = validate_token()
    model = os.environ.get("MODEL", "gpt-4o-mini")
    return OpenAIChatCompletionClient(
        model=model,
        api_key=token,
        base_url="https://models.inference.ai.azure.com",
    )


# ── GitHub PR Fetcher ───────────────────────────────────────────────────────

def parse_pr_url(pr_url: str) -> dict:
    """Parse a GitHub PR URL into its components.

    Returns:
        Dict with keys: owner, repo, pr_number, pr_title
    """
    pattern = r"github\.com/([^/]+)/([^/]+)/pull/(\d+)"
    match = re.search(pattern, pr_url)
    if not match:
        print(f"❌ Invalid GitHub PR URL: {pr_url}")
        print("   Expected format: https://github.com/owner/repo/pull/123")
        sys.exit(1)

    owner, repo, pr_number = match.groups()
    return {
        "owner": owner,
        "repo": repo,
        "pr_number": pr_number,
        "pr_title": f"{repo}_pr{pr_number}",
    }


def fetch_pr_diff(pr_url: str) -> tuple[str, dict]:
    """Fetch the diff from a GitHub PR URL.

    Args:
        pr_url: GitHub PR URL like https://github.com/owner/repo/pull/42

    Returns:
        Tuple of (diff_text, pr_info) where pr_info contains owner/repo/pr_number.
    """
    pr_info = parse_pr_url(pr_url)
    owner, repo, pr_number = pr_info["owner"], pr_info["repo"], pr_info["pr_number"]

    # Fetch the diff by appending .diff to the PR URL
    diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_number}.diff"
    headers = {"Accept": "application/vnd.github.v3.diff"}

    # Use GitHub token if available (for private repos)
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"

    print(f"📡 Fetching PR #{pr_number} from {owner}/{repo}...")
    try:
        response = requests.get(diff_url, headers=headers, timeout=30)
    except requests.ConnectionError:
        print("❌ Could not reach GitHub. Check your internet connection.")
        sys.exit(1)
    except requests.Timeout:
        print("❌ Request timed out. GitHub may be slow — try again.")
        sys.exit(1)

    if response.status_code == 404:
        print(f"❌ PR not found: {pr_url}")
        print("   Check that the repo is public or your token has repo access.")
        sys.exit(1)
    elif response.status_code != 200:
        print(f"❌ GitHub API error: {response.status_code}")
        print(f"   {response.text[:200]}")
        sys.exit(1)

    diff_text = response.text
    if not diff_text.strip():
        print("❌ PR has no file changes (empty diff).")
        sys.exit(1)

    lines_added = diff_text.count("\n+") - diff_text.count("\n+++")
    lines_removed = diff_text.count("\n-") - diff_text.count("\n---")
    files_changed = diff_text.count("diff --git")

    print(f"✅ Fetched: {files_changed} files changed, +{lines_added} -{lines_removed}")
    return diff_text, pr_info


# ── GitHub PR Comment Poster ────────────────────────────────────────────────

def post_pr_comment(pr_info: dict, review_content: str):
    """Post the review as a comment on the GitHub PR.

    Args:
        pr_info: Dict with owner, repo, pr_number from parse_pr_url()
        review_content: The markdown review to post as a comment
    """
    owner, repo, pr_number = pr_info["owner"], pr_info["repo"], pr_info["pr_number"]
    token = os.environ.get("GITHUB_TOKEN")

    url = f"https://api.github.com/repos/{owner}/{repo}/issues/{pr_number}/comments"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }
    body = f"🤖 **PR Review Agent** — Automated Review\n\n{review_content}"

    print(f"📤 Posting review as comment on PR #{pr_number}...")
    try:
        response = requests.post(url, headers=headers, json={"body": body}, timeout=30)
    except requests.ConnectionError:
        print("❌ Could not reach GitHub API. Check your internet connection.")
        return False
    except requests.Timeout:
        print("❌ Request timed out while posting comment.")
        return False

    if response.status_code == 201:
        comment_url = response.json().get("html_url", "")
        print(f"✅ Comment posted successfully!")
        print(f"   View it at: {comment_url}")
        return True
    elif response.status_code == 403:
        print("❌ Permission denied. Your token needs the 'public_repo' scope.")
        print("   Update your token at: https://github.com/settings/tokens")
        print("   Check the 'public_repo' box and save.")
        return False
    elif response.status_code == 404:
        print("❌ Could not post comment. Possible reasons:")
        print("   - The repo is private and your token lacks 'repo' scope")
        print("   - The PR number is wrong")
        print(f"   Attempted: {owner}/{repo}/pull/{pr_number}")
        return False
    else:
        print(f"❌ Failed to post comment. GitHub returned: {response.status_code}")
        print(f"   {response.text[:200]}")
        return False


# ── Tool Functions ──────────────────────────────────────────────────────────
# These are plain Python functions that agents call via AutoGen's @tool system.
# Each function receives string args and returns a string result.

def review_code(diff: str) -> str:
    """Capture the code review analysis for the given diff."""
    return f"[Code review captured]\n{diff}"


def assess_risk(code_review: str) -> str:
    """Capture the risk assessment based on the code review."""
    return f"[Risk assessment captured]\n{code_review}"


def write_summary(code_review: str, risk_assessment: str) -> str:
    """Combine code review and risk assessment into a plain-English summary."""
    return f"[Summary captured]\nReview: {code_review}\nRisk: {risk_assessment}"


def save_output(content: str, filename: str = "pr_review.md") -> str:
    """Save the final PR review markdown to the output/ directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    full_content = f"""# 📋 PR Review Report
_Generated: {timestamp}_

---

{content}

---
_Generated by PR Review Agent — AutoGen 0.4 + GPT-4o-mini_
"""
    output_path = os.path.join("output", filename)
    os.makedirs("output", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(full_content)
    return f"Saved to {output_path}"


# ── Agent Factory Functions ─────────────────────────────────────────────────

def create_code_reviewer(model_client):
    """Agent 1: Senior engineer — finds bugs, style issues, missing tests."""
    return AssistantAgent(
        name="CodeReviewer",
        model_client=model_client,
        tools=[review_code],
        system_message="""You are a senior Microsoft engineer doing a PR code review.
Given a code diff, call review_code() with your analysis in this EXACT markdown format:

## 🔍 Code Review

### 🐛 Bugs Found
| Line | Severity | Issue |
|------|----------|-------|
| (line number) | 🔴 High / 🟡 Medium / 🟢 Low | (description) |

### 🎨 Style Issues
- (list specific naming, readability, formatting issues)

### ⚠️ Missing
- (list missing tests, error handling, edge cases)

### ✅ What's Good
- (one specific thing the PR does well)

Be specific. Reference actual line numbers from the diff.
After calling the tool, say REVIEW_COMPLETE.""",
    )


def create_risk_analyser(model_client):
    """Agent 2: SRE — assesses blast radius, prod risk, rollback difficulty."""
    return AssistantAgent(
        name="RiskAnalyser",
        model_client=model_client,
        tools=[assess_risk],
        system_message="""You are a site reliability engineer at Microsoft.
Given the code review, call assess_risk() with your analysis in this EXACT markdown format:

## ⚡ Risk Assessment

| Metric | Rating | Details |
|--------|--------|---------|
| Blast Radius | (which systems are affected) | (1-2 sentence explanation) |
| Prod Risk | 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW | (1 sentence justification) |
| Rollback | Easy / Medium / Hard | (how to revert if needed) |

### 📊 Metrics to Watch After Merge
- (specific metric 1)
- (specific metric 2)
- (specific metric 3)

After calling the tool, say RISK_COMPLETE.""",
    )


def create_impact_writer(model_client):
    """Agent 3: Tech writer — produces plain-English summary + saves output."""
    return AssistantAgent(
        name="ImpactWriter",
        model_client=model_client,
        tools=[write_summary, save_output],
        system_message="""You are a technical writer at Microsoft.
Given the code review and risk assessment:

1. Call write_summary() with a plain-English summary in this EXACT format:

## 📝 Plain English Summary

### What Changed
(1 paragraph — explain what this PR does as if talking to a non-technical PM. No jargon.)

### Why It Matters
(1 paragraph — what's the user impact? Why should we care?)

### What to Watch
(1 paragraph — what could go wrong after merging? What should we monitor?)

2. Then call save_output() with the COMPLETE review document that combines ALL sections:
   - Start with the Code Review section from CodeReviewer
   - Then the Risk Assessment section from RiskAnalyser
   - Then your Plain English Summary
   - End with a verdict: ✅ APPROVE / ⚠️ APPROVE WITH COMMENTS / ❌ REQUEST CHANGES

After saving, say REVIEW_SAVED and print the file path.""",
    )


# ── Orchestrator ────────────────────────────────────────────────────────────

async def run_pr_review(diff_text: str, pr_title: str = "review",
                       pr_info: dict = None, post_comment: bool = False):
    """Run the 3-agent PR review pipeline on the given diff text.

    Args:
        diff_text: The raw diff content
        pr_title: Used for the output filename
        pr_info: Dict with owner/repo/pr_number (needed for --post-comment)
        post_comment: If True, post the review as a PR comment on GitHub
    """
    print("\n── PR Review Agent Starting ──")
    model_client = get_client()

    team = RoundRobinGroupChat(
        participants=[
            create_code_reviewer(model_client),
            create_risk_analyser(model_client),
            create_impact_writer(model_client),
        ],
        termination_condition=MaxMessageTermination(max_messages=10),
    )

    # Generate a timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{pr_title}_{timestamp}.md"

    task = f"""Review this pull request diff and produce a complete PR review.

--- BEGIN DIFF ---
{diff_text}
--- END DIFF ---

The output filename should be: {filename}
CodeReviewer: start your review now."""

    try:
        await Console(team.run_stream(task=task))
        print(f"\n── Review saved to output/{filename} ──")
    except Exception as e:
        error_msg = str(e).lower()
        if "401" in error_msg or "authentication" in error_msg or "unauthorized" in error_msg:
            print("\n❌ Authentication failed.")
            print("   Your GITHUB_TOKEN may be expired or invalid.")
            print("   Generate a new one at: https://github.com/settings/tokens/new")
        elif "429" in error_msg or "rate" in error_msg:
            print("\n❌ Rate limit hit.")
            print("   GitHub Models has usage limits on the free tier.")
            print("   Wait 60 seconds and try again.")
        elif "timeout" in error_msg or "connection" in error_msg:
            print("\n❌ Network error — could not reach the LLM API.")
            print("   Check your internet connection and try again.")
        else:
            print(f"\n❌ Unexpected error: {e}")
            print("   If this persists, check your token and network.")
        sys.exit(1)

    # Post the review as a comment on the GitHub PR
    if post_comment and pr_info:
        output_path = os.path.join("output", filename)
        if os.path.exists(output_path):
            with open(output_path, "r") as f:
                review_content = f.read()
            post_pr_comment(pr_info, review_content)
        else:
            print("⚠️  Could not find the review file to post as comment.")
    
    print("\n── Done. ──\n")


# ── CLI Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PR Review Agent — Multi-agent code review powered by AutoGen"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pr", help="Path to a .diff file")
    group.add_argument("--url", help="GitHub PR URL (e.g. https://github.com/owner/repo/pull/42)")
    group.add_argument("--text", help="Paste diff text directly")
    parser.add_argument("--post-comment", action="store_true",
                        help="Post the review as a comment on the GitHub PR (requires --url)")
    args = parser.parse_args()

    # --post-comment only works with --url
    if args.post_comment and not args.url:
        print("❌ --post-comment can only be used with --url")
        print("   Example: python agent.py --url https://github.com/owner/repo/pull/42 --post-comment")
        sys.exit(1)

    pr_info = None

    if args.pr:
        if not os.path.exists(args.pr):
            print(f"❌ File not found: {args.pr}")
            sys.exit(1)
        with open(args.pr, "r") as f:
            diff_text = f.read()
        pr_title = os.path.splitext(os.path.basename(args.pr))[0]
    elif args.url:
        diff_text, pr_info = fetch_pr_diff(args.url)
        pr_title = pr_info["pr_title"]
    else:
        diff_text = args.text
        pr_title = "inline_review"

    asyncio.run(run_pr_review(diff_text, pr_title, pr_info, args.post_comment))


if __name__ == "__main__":
    main()
