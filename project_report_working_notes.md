# FIPL Winter Assessment 2026–27 — AI Support Ticket Assistant

**Working notes only — not the submission report.** Use the original report template and write your own explanations. The assessment prohibits AI-written or AI-edited report prose.

Candidate: DIPANJAN (confirm spelling)

## Evidence available

| Item | Recorded value |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| Python | 3.10.12 |
| Index version | 1.0 |
| Historical tickets | 60 |
| Module notes | 5 |
| Search documents | 65 |
| Public solutions | 60 |
| Restricted solutions | 10 |

Initial configuration: local provider, baseline-v0. Repository cleanup: 20 Zone.Identifier files removed; remaining count zero. BaselineRetriever and AnswerBuilder smoke-tested.

## Report planning prompts (not official template headings)

1. Problem: What support-ticket problem did you solve? What are the required outputs?
2. Design: Why did you choose your retrieval and classification approach? How is restricted information protected?
3. Implementation: Which modules did you implement? Describe the actual flow from your source code.
4. Experiments: What baseline did you measure? What changes did you make? Retrieve actual baseline scores before claiming improvements.
5. Testing: Which tests passed? What edge cases failed? Capture a fresh test run.
6. Results: Copy the exact metrics from your current metrics.json. Do not rely on earlier unverified numbers.
7. Limitations: What did you observe, and what would you improve?

## Ubuntu screenshot evidence

Run from the repository root, in order. These are evidence-collection commands, not a claim that they have already been executed. Use your README for the exact evaluation and validation commands.

### Screenshot 1 — environment

```bash
cd ~/force_intellect/FIPL-Winter-Assessment26-27-main/FIPL-Winter-Assessment26-27-main
source .venv/bin/activate
pwd
lsb_release -ds
python --version
python -m pip --version
git --version
```

### Screenshot 2 — repository and cleanup

```bash
git status --short
git log -8 --oneline
find . -type f -name '*:Zone.Identifier' | wc -l
```

### Screenshot 3 — knowledge index

```bash
ls -lah index/
cat index/metadata.json
```

If rebuilding is necessary, the previously successful command was `python -m solution index --tickets data/tickets/past_tickets.json`. It may overwrite index outputs; capture existing evidence first.

### Screenshot 4 — tests

```bash
python -m pytest -q
```

### Screenshot 5 — evaluation metrics

```bash
find . -not -path './.venv/*' -not -path './.git/*' -name metrics.json -print
ls -lah submission/
python -m json.tool submission/metrics.json
```

If metrics.json is elsewhere, substitute the actual path found above.

### Screenshot 6 — official instructions and final validation

```bash
cat docs/REPORT.md
ls -lah submission_templates/
grep -inE 'evaluat|validat|submission' README.md
```

Run the exact evaluation and final validation commands shown in the README. Capture the real output, including any failures. The shared chat was inaccessible, so the exact validator invocation and latest metrics could not be independently recovered.

## Screenshot checklist

- [ ] Environment and repository path
- [ ] Git history and cleanup
- [ ] Index metadata
- [ ] Full test result
- [ ] Evaluation metrics
- [ ] Final validation result

Do not display .env, API keys, or private solution contents. Do not edit screenshots to change results. Use Ubuntu's screenshot utility (Print Screen) to capture the terminal.
