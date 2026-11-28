#!/usr/bin/env bash
# vq.sh - pause-aware single-GPU job queue (PAI-SG VLM/VLA).
# jobs file : $VQ_BASE/queue/jobs.txt   lines "name | est_minutes | command"
# states    : queue/state/<name>.{start,done,fail,paused,skip}
# control   : touch queue/PAUSE -> current job gets SIGTERM (saves checkpoint), runner exits
#             touch queue/STOP  -> current job finishes, no new job starts
# env       : CUTOFF="2026-11-26 15:45" (no new job that would end after it)
#             HARD_STOP="2026-11-26 16:30" (pause running job at this time)
#             GPU_GUARD=1 (wait while other processes use the GPU)
# battery   : BATTERY_GUARD=1 (default) pauses the job on battery and resumes when AC returns
# resume    : rm -f queue/PAUSE queue/STOP queue/state/*.skip ; start runner again.
#             paused jobs re-run and continue from their last checkpoint.
set -u
BASE=${VQ_BASE:-$HOME/VLA_Wave1}
Q=$BASE/queue; S=$Q/state; L=$BASE/logs
mkdir -p "$S" "$L"
POLL=${VQ_POLL:-10}
GRACE=${VQ_GRACE:-180}
GPU_GUARD=${GPU_GUARD:-1}
BATTERY_GUARD=${BATTERY_GUARD:-1}   # pause on battery, resume automatically when AC returns
CUT_E=0; HARD_E=0
[ -n "${CUTOFF:-}" ] && CUT_E=$(date -d "$CUTOFF" +%s)
[ -n "${HARD_STOP:-}" ] && HARD_E=$(date -d "$HARD_STOP" +%s)

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L/queue.log"; }
child=0; cur=""

stop_child(){   # graceful: SIGTERM to the whole process group, then wait
  if [ "$child" -ne 0 ] && kill -0 "$child" 2>/dev/null; then
    log "pausing $cur (SIGTERM, grace ${GRACE}s)"
    kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child"
    local t=0
    while kill -0 "$child" 2>/dev/null && [ $t -lt "$GRACE" ]; do sleep 1; t=$((t+1)); done
    if kill -0 "$child" 2>/dev/null; then log "grace over -> SIGKILL $cur"; kill -KILL -- "-$child" 2>/dev/null; fi
    wait "$child" 2>/dev/null
    rm -f "$S/$cur.start"; touch "$S/$cur.paused"
  fi
}
trap 'log "runner interrupted"; stop_child; exit 130' INT TERM

other_gpu_users(){   # pids on GPU that are not ours
  command -v nvidia-smi >/dev/null || { echo 0; return; }
  local n=0 p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    if [ "$child" -eq 0 ] || ! ps -o sid= -p "$p" 2>/dev/null | grep -qw "$child"; then n=$((n+1)); fi
  done; echo $n
}

ac_online(){   # 1 if mains power connected (or unknown), 0 if on battery
  if [ -n "${VQ_AC_FILE:-}" ]; then cat "$VQ_AC_FILE"; return; fi
  local d
  for d in /sys/class/power_supply/*; do
    [ -f "$d/type" ] && [ "$(cat "$d/type")" = "Mains" ] && [ -f "$d/online" ] && { cat "$d/online"; return; }
  done
  echo 1
}
wait_for_ac(){
  [ "$BATTERY_GUARD" = 1 ] || return 0
  if [ "$(ac_online)" != 1 ]; then
    log "on battery -> waiting for AC power (checks every 30 s)"
    while [ "$(ac_online)" != 1 ]; do
      sleep "${VQ_AC_POLL:-30}"
      [ -f "$Q/PAUSE" ] || [ -f "$Q/STOP" ] && return 1
      [ "$HARD_E" -gt 0 ] && [ "$(date +%s)" -ge "$HARD_E" ] && return 1
    done
    log "AC power back -> continuing"
  fi
  return 0
}

next_job(){   # prints "name|est|cmd" of the first runnable job
  [ -f "$Q/jobs.txt" ] || return 1
  while IFS= read -r line; do
    line="${line%%#*}"; [ -z "${line// }" ] && continue
    local name est cmd
    name=$(echo "$line" | cut -d'|' -f1 | xargs); est=$(echo "$line" | cut -d'|' -f2 | xargs)
    cmd=$(echo "$line" | cut -d'|' -f3-)
    [ -z "$name" ] && continue
    for st in done fail skip; do [ -f "$S/$name.$st" ] && continue 2; done
    echo "$name|$est|$cmd"; return 0
  done < "$Q/jobs.txt"
  return 1
}

log "queue start BASE=$BASE CUTOFF=${CUTOFF:-none} HARD_STOP=${HARD_STOP:-none}"
while true; do
  [ -f "$Q/STOP" ] && { log "STOP file -> exit"; break; }
  [ -f "$Q/PAUSE" ] && { log "PAUSE file -> exit"; break; }
  now=$(date +%s)
  [ "$HARD_E" -gt 0 ] && [ "$now" -ge "$HARD_E" ] && { log "HARD_STOP reached -> exit"; break; }
  wait_for_ac || continue
  job=$(next_job) || { log "queue end (no runnable jobs)"; break; }
  cur=$(echo "$job" | cut -d'|' -f1); est=$(echo "$job" | cut -d'|' -f2); cmd=$(echo "$job" | cut -d'|' -f3-)
  if [ "$CUT_E" -gt 0 ] && [ $((now + est*60)) -gt "$CUT_E" ]; then
    log "skip $cur (est ${est}m passes CUTOFF)"; touch "$S/$cur.skip"; continue
  fi
  if [ "$GPU_GUARD" = 1 ]; then
    while [ "$(other_gpu_users)" -gt 0 ]; do
      log "GPU busy by other process, waiting 60s"; sleep 60
      [ -f "$Q/PAUSE" ] || [ -f "$Q/STOP" ] && break
    done
    [ -f "$Q/PAUSE" ] || [ -f "$Q/STOP" ] && continue
  fi
  resumed=""; [ -f "$S/$cur.paused" ] && resumed=" (resume)"
  rm -f "$S/$cur.paused"; touch "$S/$cur.start"
  log "start $cur$resumed est=${est}m"
  echo "===== $(date '+%F %T') start$resumed =====" >> "$L/$cur.log"
  setsid bash -c "$cmd" >> "$L/$cur.log" 2>&1 &
  child=$!
  while kill -0 "$child" 2>/dev/null; do
    sleep "$POLL"
    if [ -f "$Q/PAUSE" ]; then stop_child; log "paused $cur by PAUSE"; child=0; exit 0; fi
    if [ "$HARD_E" -gt 0 ] && [ "$(date +%s)" -ge "$HARD_E" ]; then stop_child; log "paused $cur by HARD_STOP"; child=0; exit 0; fi
    if [ "$BATTERY_GUARD" = 1 ] && [ "$(ac_online)" != 1 ]; then
      log "AC power lost -> pausing $cur (checkpoint kept)"; stop_child; child=0; continue 2
    fi
  done
  wait "$child"; rc=$?; child=0
  rm -f "$S/$cur.start"
  if [ $rc -eq 0 ]; then touch "$S/$cur.done"; log "done $cur"
  elif [ $rc -eq 143 ] || [ $rc -eq 130 ]; then touch "$S/$cur.paused"; log "job $cur stopped itself rc=$rc -> paused"
  else touch "$S/$cur.fail"; log "FAIL $cur rc=$rc (see logs/$cur.log)"; fi
done
log "queue exit"
