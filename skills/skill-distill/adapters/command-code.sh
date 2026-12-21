#!/usr/bin/env bash
# Command Code CLI (`command-code` / `cmd`).
# Defaults MODEL to deepseek/deepseek-v4.1-flash (latest V4.1 Flash on Command Code).
# Override via --student command-code:<model> or pass extra flags in STUDENT_ARGS (e.g. --effort high --max-turns 150).
set -uo pipefail
cd "$WORKSPACE" || exit 2
if ! command -v command-code >/dev/null 2>&1; then
    for _p in "${NVM_BIN:-}" "$HOME"/.nvm/versions/node/*/bin; do
        [ -n "$_p" ] && [ -x "$_p/command-code" ] && export PATH="$_p:$PATH" && break
    done
fi
MODEL="${MODEL:-deepseek/deepseek-v4.1-flash}"
command-code -p --model "$MODEL" --yolo --trust --output-format json \
    --no-skills --no-plugins --safe-mode --skip-onboarding --no-auto-update --no-session \
    ${STUDENT_ARGS:-} -- "$(cat "$PROMPT_FILE")" \
  | tee "$TRACE_DIR/session.jsonl" \
  | python3 -c 'import sys,json
for l in sys.stdin:
    try: o=json.loads(l)
    except Exception: continue
    t=o.get("type")
    if t=="event":
        ev=o.get("event") or {}
        et=ev.get("type")
        if et=="message_end":
            for b in ev.get("content") or []:
                if not isinstance(b,dict): continue
                bt=b.get("type")
                if bt=="text" and b.get("text","").strip():
                    print("agent:",b["text"][:400],flush=True)
                elif bt=="tool_use":
                    print("tool:",b.get("name"),json.dumps(b.get("input"))[:200],flush=True)
        elif et in ("tool_completed","tool_failed","tool_error"):
            res=ev.get("result") or ev.get("error") or ""
            if isinstance(res,list):
                res="\n".join(b.get("text","") for b in res if isinstance(b,dict))
            prefix="tool_err:" if et!="tool_completed" else "  ->"
            print(prefix,ev.get("toolName","tool"),str(res).strip()[:200],flush=True)
    elif t=="result":
        u=o.get("usage") or {}
        print("result:",o.get("subtype"),"stop="+str(o.get("stopReason")),
              "in="+str(u.get("inputTokens")),"out="+str(u.get("outputTokens")),flush=True)'
exit ${PIPESTATUS[0]}
