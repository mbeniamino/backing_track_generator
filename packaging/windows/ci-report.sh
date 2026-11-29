#!/usr/bin/env bash
# CI only: after a failed build, the failures as GitHub annotations (readable
# without signing in; each is cut at about 4 KB, so they are kept short):
# per failing test its failure lines, and for a test that crashed, where the
# exception was thrown (the test rerun under gdb).
#
#   packaging/windows/ci-report.sh LOG BUILD_DIR

log=$1
build=$2

annotate() { # TITLE TEXT
    local text=${2:0:3500}
    text=${text//'%'/'%25'}
    text=${text//$'\r'/}
    echo "::error title=$1::${text//$'\n'/'%0A'}"
}

failed=$(sed -n '/tests FAILED/,$p' "$log" | sed -n 's/^[[:space:]]*[0-9]* - \([a-z_]*\) (\(.*\))$/\1 \2/p')
if [[ -z $failed ]]; then
    annotate "Build errors" "$(grep -E 'error|Error|undefined reference|cannot|FAILED' "$log" | head -n 30)"
    exit 0
fi

while read -r test kind; do
    # Its output in the log: from its status line to the next one.
    out=$(awk -v t="$test" '$0 ~ ("Test +#[0-9]+: " t " ") { p = 1; print; next } /^ *[0-9]+\/[0-9]+ Test +#/ { p = 0 } p' "$log")
    annotate "$test ($kind)" "$(grep -E 'Test +#|FAIL!|QFATAL|QWARN|Loc:|Actual|Expected|Uncaught|exception|Totals' <<<"$out" | head -n 40)"
    if [[ $kind == Exception || $kind == SEGFAULT ]]; then
        exe=$build/tests/$test.exe
        # Every throw with a short backtrace, then where it crashed: the last
        # throws before the end are the culprit.
        gdbscript=$(mktemp)
        printf '%s\n' 'set pagination off' 'set print thread-events off' 'catch throw' 'commands' 'silent' \
            'bt 6' 'continue' 'end' 'run' 'bt 20' >"$gdbscript"
        trace=$(cd "$build/tests" && QT_QPA_PLATFORM=offscreen timeout 300 gdb -batch -nx -x "$gdbscript" \
            --args "$exe" -nocrashhandler 2>&1 | grep -vE '^PASS|^\[|^Thread|^warning' | tail -n 45)
        annotate "$test: where it throws (gdb)" "$trace"
    fi
done <<<"$failed"
