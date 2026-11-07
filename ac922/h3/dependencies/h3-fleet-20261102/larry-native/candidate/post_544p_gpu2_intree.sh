# GPU2 IN-TREE fork of post_544p_gpu0.sh for the encoder-service post executor
# (2026-11-02; design: encoder-service-20261102/POST-EXECUTOR-PLAN.md). Runs as
# a descendant of the resident GPU2 guard tree (supervisor_gpu2.sh), hence:
#   - GPU whitelist: 2 only; no numactl (follows the validated GPU2 fork wiring
#     prod-launch-phase2-20261101/lane-544p243f-v01/post_544p_gpu2.sh);
#   - stage 2 runs postfast-inner DIRECTLY: the outer resident guard already
#     holds GPU2.lock; a nested gpu2_guard would self-deadlock on the flock;
#   - stage 2 first gates on the resident encoder sock (answered stats = idle;
#     unreachable = server down). Never abandons a stats connection (server
#     send() lacks MSG_NOSIGNAL -> SIGPIPE hazard). Everything else identical
#     to the GPU0 fork.
#!/bin/bash
# ---------------------------------------------------------------------------
# Phase-2 fork (2026-10-31): fork of 10s-544p post_10s544p.sh for the 544p
# v0.1 films. ONLY changes: W parameterized (per 544p lane), post guard =
# Phase-2 per-card variant (GPU env var; VAE stages run on the SAME card that
# sampled; GPU2 never touched), numactl node8 pinning, DELIV name. Stages,
# judge frames, libx265 fast crf16 hvc1 lanczos: unchanged.
# post-10s544p: post chain for the lx2v 4-step x 4B-ctx x chunk-512 x 10s@960x544x243f arm (2026-11-01).
# Fork of h3-lx2v-4step-4bctx-chunk512-20261101/post_chunk512.sh (itself a fork
# chain back to post_4bctx.sh). Changes vs chunk512:
#   - W points at this lane; stage scripts (handoff/shared_stage/bridge twin/
#     lightvae driver/audio prepare) are LANE-PRIVATE copies with 960x544x243f
#     geometry (latent 60x34x72, audio length 405 = 10.125 s)
#   - acceptance: nb_read_frames=243 (native 10.125 s @ 24 fps), AAC ~10.1 s
#   - judge frame set = task 12-frame ladder f000..f239
#   - deliverable: libx265 fast crf16 hvc1 lanczos 1920x1088 (960x544 x2)
# Everything else byte-identical in behavior (guards, remux, sha pins).
set -uo pipefail
W=${W:?lane dir required}
OPT=$W/postopt-10s544p
RUN=$1
GUARD=$2
POST=${3:-${RUN}-post4}
DELIV=${4:-phase2-gpu${GPU}-544p-124f-1080p.mp4}
LOGS=$W/logs
PY=/home/user1/ac922-video-a14b-research-20261024/venv/bin/python
GPU=${GPU:?'GPU env var required (3/4/5)'}
# v0.1 two-geometry parameterization (2026-11-01): the 124f lanes export their
# own sets; unset = the original 243f behavior (film 3), byte-identical path.
EXPECT_FRAMES=${EXPECT_FRAMES:-243}
JUDGE_LIST=${JUDGE_LIST:-"0 20 40 60 80 100 120 140 160 180 200 239"}
JUDGE1080_LIST=${JUDGE1080_LIST:-"0 60 120 239"}
JUDGE_SEL=$(printf "+eq(n\\,%s)" $JUDGE_LIST | cut -c2-)
JUDGE1080_SEL=$(printf "+eq(n\\,%s)" $JUDGE1080_LIST | cut -c2-)
case $GPU in 2) : ;; *) echo "gpu $GPU not wired (GPU2 in-tree fork: 2 only)"; exit 2 ;; esac  # GPU2 in-tree fork: resident guard tree already owns the card; no numactl (GPU2 fork green wiring)
export H3_I2V_REFINED_CONTEXT_SHA256=${H3_I2V_REFINED_CONTEXT_SHA256:-$(sha256sum /home/debian/research/h3-lx2v-4step-4bctx-20261101/encoder-chain/refiner/refined_context.f32 | cut -d" " -f1)}
mkdir -p $LOGS $POST
echo "POST4=$POST" > $LOGS/post4.env
echo "H3_I2V_REFINED_CONTEXT_SHA256=$H3_I2V_REFINED_CONTEXT_SHA256" >> $LOGS/post4.env

t0=$(date -u +%s.%N)

# ---- stage 1: handoff (lane-private 10s-544p bridge twin) ----------------
echo "=== stage handoff start $(date -u +%H:%M:%S.%N)"
$PY $W/handoff_i2v_4step124f.py \
  --source-manifest $RUN/manifest.json \
  --guard-result $GUARD/guard-result.json \
  --output-dir $POST/handoff > $LOGS/post4-handoff.log 2>&1
RC=$?
echo "stage handoff rc=$RC t=+$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}")"
[ $RC -ne 0 ] && { echo HANDOFF_FAILED; tail -30 $LOGS/post4-handoff.log; exit 1; }

# ---- stage 2: single guard, parallel audio + fused lightvae --------------
echo "=== stage guard-combined start $(date -u +%H:%M:%S.%N)"
# in-tree serialization gate: block until the resident encoder server answers a
# stats op (serial accept loop: an answered stats = idle at that instant) or the
# sock is unreachable (server down -> VRAM free). No client-side timeout on
# purpose: the server send() lacks MSG_NOSIGNAL, an abandoned queued connection
# could SIGPIPE-kill it. See encoder-service-20261102/POST-EXECUTOR-PLAN.md.
ENCODER_SOCK=${ENCODER_SOCK:-/dev/shm/encoder-gpu2.sock}
gate_s=$(date -u +%s.%N)
while :; do
  B=$($PY - "$ENCODER_SOCK" <<'PYG'
import socket, sys, json
s = socket.socket(socket.AF_UNIX)
try:
    s.connect(sys.argv[1]); s.sendall(b'{"v":1,"op":"stats"}\n')
    buf = b""
    while b"\n" not in buf:
        c = s.recv(65536)
        if not c: break
        buf += c
    print(json.loads(buf.split(b"\n")[0]).get("busy", "?"))
except Exception:
    print("UNREACHABLE")
finally:
    try: s.close()
    except Exception: pass
PYG
)
  [ "$B" = "" ] && break
  [ "$B" = "UNREACHABLE" ] && { echo "gate: encoder sock unreachable, proceeding"; break; }
  echo "gate: encoder busy ($B), waiting"; sleep 10
done
echo "gate open after $(awk "BEGIN{printf \"%.1f\", $(date -u +%s.%N) - $gate_s}")s"

bash $OPT/postfast-inner-4step.sh $POST > $LOGS/post4-guard.log 2>&1
RC=$?
echo "stage guard-combined rc=$RC t=+$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}")"
[ $RC -ne 0 ] && { echo GUARD_COMBINED_FAILED; cat $LOGS/post4-guard.log; tail -20 $POST/light-fused.log 2>/dev/null; cat $POST/guard-combined/guard-result.json 2>/dev/null; exit 1; }

VIDEO_MP4=$POST/light-fused/h3-native960x544-video.mp4
[ -f "$VIDEO_MP4" ] || VIDEO_MP4=$POST/light-fused-r2/h3-native960x544-video.mp4
[ -f "$VIDEO_MP4" ] || { echo FUSED_MP4_MISSING; exit 1; }
[ -f $POST/audio/audio.f32 ] || { echo AUDIO_F32_MISSING; exit 1; }

# ---- stage 3: audio interleave + stream-copy remux -----------------------
echo "=== stage remux start $(date -u +%H:%M:%S.%N)"
$PY $OPT/interleave_audio_f32.py \
  --audio-f32 $POST/audio/audio.f32 \
  --output $POST/audio/audio-interleaved.f32 > $LOGS/post4-interleave.log 2>&1 \
  || { echo INTERLEAVE_FAILED; exit 1; }
ffmpeg -hide_banner -loglevel error -y \
  -i $VIDEO_MP4 \
  -f f32le -ar 32000 -ac 2 -i $POST/audio/audio-interleaved.f32 \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k \
  -movflags +faststart -y $POST/h3-native960x544-source.mp4 > $LOGS/post4-remux.log 2>&1
RC=$?
echo "stage remux rc=$RC t=+$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}")"
[ $RC -ne 0 ] && { echo REMUX_FAILED; cat $LOGS/post4-remux.log; exit 1; }

# ---- stage 4: acceptance probes ------------------------------------------
echo "=== stage accept start $(date -u +%H:%M:%S.%N)"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=nb_read_frames,width,height,r_frame_rate,codec_name \
  -of json $POST/h3-native960x544-source.mp4 > $POST/accept-ffprobe.json 2>/dev/null
ffprobe -v error -select_streams a:0 \
  -show_entries stream=codec_name,sample_rate,channels,duration -of json \
  $POST/h3-native960x544-source.mp4 > $POST/accept-audio.json 2>/dev/null
NB=$(python3 -c "import json;print(json.load(open('$POST/accept-ffprobe.json'))['streams'][0]['nb_read_frames'])")
[ "$NB" = "$EXPECT_FRAMES" ] || { echo ACCEPT_FAIL_frames=$NB; exit 1; }
ADUR=$(python3 -c "import json;print(round(float(json.load(open('$POST/accept-audio.json'))['streams'][0]['duration']),3))")
echo "stage accept nb_read_frames=$NB audio_dur=${ADUR}s t=+$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}")"

# ---- stage 5: judge frames (single pass, -xerror doubles as decode check)
#          || 1080p deliverable (libx265 fast crf16 hvc1 lanczos 1920x1088) --
# task 12-frame ladder: f000 f020 f040 f060 f080 f100 f120 f140 f160 f180 f200 f239
echo "=== stage judge||1080p start $(date -u +%H:%M:%S.%N)"
(
  mkdir -p $POST/judge
  ffmpeg -v error -xerror -i $POST/h3-native960x544-source.mp4 \
    -vf "select='$JUDGE_SEL'" \
    -fps_mode passthrough -y $POST/judge/seq%d.png > $LOGS/post4-judge.log 2>&1
  echo $? > $POST/judge.rc
) &
JPID=$!
ffmpeg -y -v error -i $POST/h3-native960x544-source.mp4 \
  -vf scale=1920:1088:flags=lanczos -c:v libx265 -preset fast -crf 16 \
  -pix_fmt yuv420p -tag:v hvc1 $POST/$DELIV > $LOGS/post4-1080p.log 2>&1
RC1080=$?
wait $JPID
RCJ=$(cat $POST/judge.rc)
echo "stage judge||1080p judge_rc=$RCJ x265_rc=$RC1080 t=+$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}")"
[ $RC1080 -ne 0 ] && { echo LANCZOS1080_FAILED; cat $LOGS/post4-1080p.log; exit 1; }
[ "$RCJ" != "0" ] && { echo JUDGE_DECODE_CHECK_FAILED; cat $LOGS/post4-judge.log; exit 1; }
(cd $POST/judge && n=0; for f in $JUDGE_LIST; do n=$((n+1)); mv seq$n.png f$(printf %03d $f).png 2>/dev/null; done)

# ---- stage 6: judge1080 single pass --------------------------------------
mkdir -p $POST/judge1080
ffmpeg -v error -xerror -i $POST/$DELIV \
  -vf "select='$JUDGE1080_SEL'" \
  -fps_mode passthrough -y $POST/judge1080/seq%d.png > $LOGS/post4-judge1080.log 2>&1
(cd $POST/judge1080 && n=0; for f in $JUDGE1080_LIST; do n=$((n+1)); mv seq$n.png f$(printf %03d $f).png 2>/dev/null; done)

ffprobe -v error -select_streams v:0 -count_frames -show_entries \
  stream=codec_name,codec_tag_string,width,height,pix_fmt,nb_read_frames -of json \
  $POST/$DELIV > $POST/accept-1080p.json 2>/dev/null

echo "POST4_DONE total_s=$(awk "BEGIN{printf \"%.2f\", $(date -u +%s.%N) - $t0}") $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "native:  $(sha256sum $POST/h3-native960x544-source.mp4 | cut -c1-72)"
echo "1080p:   $(sha256sum $POST/$DELIV | cut -c1-72)"
