#!/usr/bin/env bash
# Update the Parameter Golf analysis with new data from the agent logs.
# Usage: ./update_analysis.sh
#
# This invokes Claude Code with the update prompt to analyze any new
# agent sessions and update the analysis documents and plots.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check that the parameter_golf repo exists
PARAM_GOLF="../parameter_golf"
if [ ! -d "$PARAM_GOLF/agent_logs" ]; then
    # Try the alternate path with hyphen
    PARAM_GOLF="../parameter-golf"
fi

if [ ! -d "$PARAM_GOLF/agent_logs" ]; then
    echo "Error: Cannot find parameter_golf repo at ../parameter_golf or ../parameter-golf"
    exit 1
fi

echo "=== Parameter Golf Analysis Updater ==="
echo "Agent logs: $PARAM_GOLF/agent_logs/"
echo "Analysis:   $SCRIPT_DIR/"
echo ""

# Count new logs since last update
LAST_DATE=$(tail -1 experiments.csv | cut -d, -f1)
echo "Last analyzed date: $LAST_DATE"

NEW_LOGS=$(find "$PARAM_GOLF/agent_logs" -name "*.log" -newer experiments.csv 2>/dev/null | wc -l | tr -d ' ')
echo "New log files found: $NEW_LOGS"
echo ""

if [ "$NEW_LOGS" -eq 0 ]; then
    echo "No new logs to analyze. Run this again after more agent sessions."
    exit 0
fi

# Read the update prompt
PROMPT=$(sed -n '/^```$/,/^```$/p' UPDATE_PROMPT.md | sed '1d;$d')

echo "Launching Claude Code to update analysis..."
echo ""

claude --print "$PROMPT"
