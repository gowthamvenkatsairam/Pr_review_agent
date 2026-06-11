# PR Review Agent

A multi-agent CLI tool that automatically reviews GitHub pull requests. It fetches a PR diff, runs it through a three-agent pipeline (code review → risk assessment → plain-English summary), saves a markdown report, and can optionally post the review as a comment directly on the PR.

Built with [AutoGen 0.4](https://github.com/microsoft/autogen) and [GitHub Models](https://github.com/marketplace/models) (free tier).

## How it works

Three agents collaborate in sequence via a `RoundRobinGroupChat`:

1. **CodeReviewer** — Finds bugs, style issues, and missing tests. References actual line numbers from the diff.
2. **RiskAnalyser** — Assesses blast radius, production risk level, and rollback difficulty.
3. **ImpactWriter** — Writes a plain-English summary for non-technical stakeholders, then saves the combined report to `output/`.

## Setup

**1. Clone and create a virtual environment**

```bash
git clone <repo-url>
cd pr_reviewer
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure your GitHub token**

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your token:

```
GITHUB_TOKEN=ghp_your_token_here
```

Get a token at [github.com/settings/tokens/new](https://github.com/settings/tokens/new). No special scopes are required for public repos; add `public_repo` if you want to post review comments.

You can also set `MODEL` to any model available on GitHub Models (e.g. `gpt-4o`, `meta-llama-3.1-70b-instruct`). Defaults to `gpt-4o-mini`.

## Usage

**Review a local diff file**

```bash
python agent.py --pr sample_prs/sample.diff
```

**Review a live GitHub PR by URL**

```bash
python agent.py --url https://github.com/owner/repo/pull/42
```

**Review a live PR and post the result as a GitHub comment**

```bash
python agent.py --url https://github.com/owner/repo/pull/42 --post-comment
```

**Pass a diff inline**

```bash
python agent.py --text "diff --git a/..."
```

Reports are saved to `output/<pr-title>_<timestamp>.md`.

## Project structure

```
pr_reviewer/
├── agent.py          # Main agent pipeline and CLI entry point
├── sample_prs/
│   └── sample.diff   # Example diff for testing
├── output/           # Generated review reports (gitignored)
├── .env.example      # Environment variable template
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- A GitHub account (for the free GitHub Models API)

```
autogen-agentchat>=0.4
autogen-ext[openai]
python-dotenv
requests
```

## Rate limits

GitHub Models has free-tier usage limits. If you hit a 429 error, wait 60 seconds and retry. For production workloads, swap the client in `agent.py` to `AzureOpenAIChatCompletionClient` with your Azure OpenAI credentials.
