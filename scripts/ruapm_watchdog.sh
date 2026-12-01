#!/bin/bash
# ==============================================================================
# ruapm_watchdog.sh - Single-Instance Flight Controller Process Watchdog
#
# Monitors /usr/bin/RuAPM_Cli and automatically restarts it inside tmux session
# `aps` if it crashes or exits unexpectedly.
#
# Safety guarantees:
#   1. Exclusive flock (/var/run/ruapm_watchdog.lock) prevents multiple watchdogs.
#   2. Strict 0-PID double-check prevents dual RuAPM_Cli instances under all races.
#   3. Cleans empty `aps` tmux sessions left behind by ttyd (:7681) before launch.
#   4. Honors maintenance pause (/tmp/ruapm_watchdog.pause), Ru_Calibrating, & opkg.
#   5. Crash-loop backoff (5 crashes / 60s -> 15s cooldown) & 2MB log rotation.
#
# Usage:
#   ruapm_watchdog.sh start    # Run watchdog daemon in background
#   ruapm_watchdog.sh stop     # Stop watchdog daemon
#   ruapm_watchdog.sh pause    # Pause auto-restart (for manual RuAPM_Cli -s / deploy)
#   ruapm_watchdog.sh resume   # Resume auto-restart
#   ruapm_watchdog.sh status   # Show watchdog & RuAPM_Cli status
#   ruapm_watchdog.sh run      # Run monitor loop in foreground
# ==============================================================================

set -u

RUAPM_BIN="/usr/bin/RuAPM_Cli"
RUAPM_LOG="/usr/log/ruapm_cli.log"
TMUX_SESSION="aps"
LOCK_FILE="/var/run/ruapm_watchdog.lock"
PID_FILE="/var/run/ruapm_watchdog.pid"
PAUSE_FILE="/tmp/ruapm_watchdog.pause"
WDG_LOG="/usr/log/ruapm_watchdog.log"

CHECK_INTERVAL_S=2
CONFIRM_DELAY_S=1
POST_START_GRACE_S=8
MAX_RESTARTS_PER_MIN=5
BACKOFF_SLEEP_S=15
MAX_WDG_LOG_BYTES=2097152       # 2 MB
MAX_RUAPM_LOG_BYTES=3221225472  # 3 GB (matches /etc/rc.local)

log_msg() {
    mkdir -p "$(dirname "$WDG_LOG")" 2>/dev/null || true
    if [ -f "$WDG_LOG" ]; then
        local sz
        sz=$(stat -c %s "$WDG_LOG" 2>/dev/null || echo 0)
        if [ "$sz" -gt "$MAX_WDG_LOG_BYTES" ]; then
            mv -f "$WDG_LOG" "${WDG_LOG}.1" 2>/dev/null || true
        fi
    fi
    printf "[%s] [ruapm-watchdog] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$WDG_LOG"
}

# Return live (non-zombie) PIDs of RuAPM_Cli
get_live_ruapm_pids() {
    local raw_pids live_pids="" p state
    raw_pids=$(pidof RuAPM_Cli 2>/dev/null || true)
    for p in $raw_pids; do
        if [ -r "/proc/$p/stat" ]; then
            state=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null || echo "")
            if [ "$state" != "Z" ] && [ "$state" != "X" ]; then
                live_pids="${live_pids:+$live_pids }$p"
            fi
        fi
    done
    echo "$live_pids"
}

should_skip_restart() {
    if [ -f "$PAUSE_FILE" ]; then
        return 0
    fi
    if [ -f "/usr/bin/Ru_Calibrating" ] || [ -n "$(pidof Ru_Calibrating 2>/dev/null || true)" ]; then
        return 0
    fi
    if [ -n "$(pidof opkg 2>/dev/null || true)" ]; then
        return 0
    fi
    return 1
}

restart_ruapm_once() {
    # Final atomic check: NEVER launch if any live RuAPM_Cli already exists
    local pids
    pids=$(get_live_ruapm_pids)
    if [ -n "$pids" ]; then
        log_msg "Skip launch: RuAPM_Cli already running (PID: $pids)"
        return 0
    fi

    # Clean up stale/empty tmux `aps` session (e.g. opened by ttyd -A -s aps)
    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        # Re-verify no RuAPM_Cli came up inside it before killing session
        if [ -n "$(get_live_ruapm_pids)" ]; then
            return 0
        fi
        log_msg "Cleaning empty tmux session '$TMUX_SESSION' before restart"
        tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
        sleep 0.2
    fi

    # Re-verify 0 live instances right before spawning
    if [ -n "$(get_live_ruapm_pids)" ]; then
        return 0
    fi

    mkdir -p "$(dirname "$RUAPM_LOG")" 2>/dev/null || true
    if [ -f "$RUAPM_LOG" ]; then
        local fsize
        fsize=$(stat -c %s "$RUAPM_LOG" 2>/dev/null || echo 0)
        if [ "$fsize" -gt "$MAX_RUAPM_LOG_BYTES" ]; then
            rm -f "$RUAPM_LOG"
            log_msg "Rotated oversized $RUAPM_LOG (${fsize} bytes)"
        fi
    fi

    log_msg "RuAPM_Cli is down -> restarting single instance in tmux '$TMUX_SESSION'..."
    if tmux new-session -d -s "$TMUX_SESSION" "$RUAPM_BIN -c 2>&1 | tee -a $RUAPM_LOG"; then
        sleep "$POST_START_GRACE_S"
        pids=$(get_live_ruapm_pids)
        if [ -n "$pids" ]; then
            log_msg "Restart succeeded: RuAPM_Cli running (PID: $pids)"
            return 0
        else
            log_msg "WARNING: RuAPM_Cli exited within ${POST_START_GRACE_S}s after restart"
            return 1
        fi
    else
        log_msg "ERROR: tmux new-session failed for '$TMUX_SESSION'"
        return 1
    fi
}

run_loop() {
    mkdir -p "$(dirname "$LOCK_FILE")" 2>/dev/null || true
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        echo "[ruapm-watchdog] Another watchdog instance is already running." >&2
        exit 0
    fi
    echo "$$" > "$PID_FILE"
    trap 'rm -f "$PID_FILE"; log_msg "Watchdog stopped (PID $$)"; exit 0' INT TERM EXIT

    log_msg "Watchdog started (PID $$, interval=${CHECK_INTERVAL_S}s)"

    if [ ! -x "$RUAPM_BIN" ]; then
        log_msg "ERROR: $RUAPM_BIN not found or not executable"
    fi

    local -a restart_times=()
    local dual_warned=0

    while true; do
        if should_skip_restart; then
            sleep "$CHECK_INTERVAL_S"
            continue
        fi

        local pids pid_count
        pids=$(get_live_ruapm_pids)
        if [ -n "$pids" ]; then
            pid_count=$(echo "$pids" | wc -w)
            if [ "$pid_count" -gt 1 ] && [ "$dual_warned" -eq 0 ]; then
                log_msg "CRITICAL WARNING: Multiple RuAPM_Cli PIDs detected ($pids)! Watchdog will NOT spawn more."
                dual_warned=1
            elif [ "$pid_count" -eq 1 ]; then
                dual_warned=0
            fi
            sleep "$CHECK_INTERVAL_S"
            continue
        fi

        # Confirm absence after short delay (avoids false trigger during clean handoff)
        sleep "$CONFIRM_DELAY_S"
        if should_skip_restart || [ -n "$(get_live_ruapm_pids)" ]; then
            continue
        fi

        # Sliding 60s window crash-loop rate limit
        local now_ts
        now_ts=$(date +%s)
        local -a recent=()
        local t
        for t in ${restart_times[@]+"${restart_times[@]}"}; do
            if [ $((now_ts - t)) -lt 60 ]; then
                recent+=("$t")
            fi
        done
        restart_times=(${recent[@]+"${recent[@]}"})

        if [ "${#restart_times[@]}" -ge "$MAX_RESTARTS_PER_MIN" ]; then
            log_msg "Crash loop detected (${#restart_times[@]} restarts in <60s). Cooling down ${BACKOFF_SLEEP_S}s..."
            sleep "$BACKOFF_SLEEP_S"
        fi

        restart_times+=("$(date +%s)")
        restart_ruapm_once || true
    done
}

cmd="${1:-status}"
case "$cmd" in
    run)
        run_loop
        ;;
    start)
        if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
            echo "[ruapm-watchdog] Already running (PID $(cat "$PID_FILE"))."
            exit 0
        fi
        nohup "$0" run >/dev/null 2>&1 &
        sleep 0.3
        echo "[ruapm-watchdog] Started in background (PID $(cat "$PID_FILE" 2>/dev/null || echo 'starting'))."
        ;;
    stop)
        if [ -f "$PID_FILE" ]; then
            wpid=$(cat "$PID_FILE" 2>/dev/null || true)
            if [ -n "$wpid" ] && kill -0 "$wpid" 2>/dev/null; then
                kill "$wpid" 2>/dev/null || true
                sleep 0.5
                echo "[ruapm-watchdog] Stopped (PID $wpid)."
                exit 0
            fi
        fi
        echo "[ruapm-watchdog] Not running."
        ;;
    pause)
        touch "$PAUSE_FILE"
        log_msg "Auto-restart PAUSED via '$0 pause'"
        echo "[ruapm-watchdog] Paused ($PAUSE_FILE created). Safe to stop/deploy RuAPM_Cli manually."
        ;;
    resume)
        rm -f "$PAUSE_FILE"
        log_msg "Auto-restart RESUMED via '$0 resume'"
        echo "[ruapm-watchdog] Resumed ($PAUSE_FILE removed)."
        ;;
    status)
        wpid="not running"
        if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
            wpid="running (PID $(cat "$PID_FILE"))"
        fi
        paused="no"
        [ -f "$PAUSE_FILE" ] && paused="YES ($PAUSE_FILE)"
        r_pids=$(get_live_ruapm_pids)
        echo "Watchdog : $wpid"
        echo "Paused   : $paused"
        echo "RuAPM_Cli: ${r_pids:-DOWN}"
        echo "Tmux aps : $(tmux has-session -t "$TMUX_SESSION" 2>/dev/null && echo 'present' || echo 'none')"
        if [ -f "$WDG_LOG" ]; then
            echo "--- Recent Watchdog Log ($WDG_LOG) ---"
            tail -n 10 "$WDG_LOG"
        fi
        ;;
    *)
        echo "Usage: $0 {start|stop|pause|resume|status|run}" >&2
        exit 1
        ;;
esac
