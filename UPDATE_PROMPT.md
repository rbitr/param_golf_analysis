# Update Analysis Prompt

Use this prompt with Claude Code to update the analysis when new agent sessions have been run.

## Prompt

```
You are updating an analysis of an autonomous ML agent competing in the OpenAI Parameter Golf challenge. The agent's work is in ../parameter_golf/ and your analysis repo is the current directory.

## Steps

1. **Find new data.** Read `experiments.csv` to see what's already been analyzed. Then check `../parameter_golf/agent_logs/` for any log files newer than the last analyzed date. Also check `../parameter_golf/BUDGET.md` and `../parameter_golf/CURRENT_BEST.md` for the latest state.

2. **Analyze new logs.** For each new agent session log (.log files are more readable than .json):
   - What experiment was attempted?
   - What were the val_bpb results?
   - What decisions did the agent make and why?
   - Any notable quotes showing reasoning?
   - Any mistakes or suboptimal choices?

3. **Update experiments.csv.** Add new rows for each experiment with results. Follow the existing column format: date, experiment, val_bpb, val_bpb_ttt, artifact_mb, artifact_valid, category, outcome, description.

4. **Update ANALYSIS.md.** Add new phase sections if warranted. Update:
   - The "Last updated" date and summary stats at the top
   - Timeline of Progress table if there are new milestones
   - Phase-by-phase analysis (add new phases)
   - "What the Agent Does Well/Poorly" if new patterns emerge
   - Key Technical Insights if new findings
   - Budget Efficiency table
   - Recommendations

5. **Regenerate plots.** Run `python plot_progress.py --save` to update the plots.

6. **Commit changes** with a message like "analysis: update through YYYY-MM-DD — N new experiments, best=X.XXXX"

Focus on extracting insights, not just listing results. Include direct quotes from logs with filenames. Look for patterns across experiments.
```
