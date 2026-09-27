#!/bin/bash
# view-in-headset.sh - plays a stereo3d.py output in the HP Reverb G2.
#
#   ./tools/view-in-headset.sh out/short_sbs.mp4          picks the correct flags for you
#   ./tools/view-in-headset.sh -n out/short_sbs.mp4       only prints the command (no headset)
#   ./tools/view-in-headset.sh -w 60 out/short_sbs.mp4    wider virtual screen = more 3D
#   ./tools/view-in-headset.sh -t 30 out/short_vr180_meta.mp4
#
# A wrapper around play360.sh (the reverb-g2-linux project). It exists for one reason: the
# player guesses the projection from metadata -> filename -> aspect ratio, and with
# stereo3d.py's outputs that chain fails in one specific, silent way:
#
#   short_sbs.mp4 is 2160x1920, i.e. 1080x1920 per eye (aspect 0.56). The filename says "sbs",
#   so the player gets the packing right, but with no projection metadata it falls back to the
#   aspect ratio, and 0.56 per eye reads as VR180 half-equirect. Result: the flat video wrapped
#   onto a 180-degree hemisphere. It looks "weird but plausible", which is exactly the expensive
#   kind of failure once you already have the headset on.
#
# With --format vr180 none of this is needed: spatial-media writes st3d + sv3d/equi and the
# player detects it on its own (confirmed in the file: st3d=2 left-right, equi bounds 0/0/.25/.25
# -> ffmpeg reports it as "tiled equirectangular" -> HalfEquirect180 + SideBySide).

set -u

SECONDS_TO_RUN=""
SCREEN_FOV=""
DRY=0
EXTRA=()

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; }

while getopts "t:w:nqh" opt; do
	case "$opt" in
		t) SECONDS_TO_RUN="$OPTARG" ;;
		w) SCREEN_FOV="$OPTARG" ;;
		n) DRY=1 ;;
		q) EXTRA+=("-q") ;;
		h) usage; exit 0 ;;
		*) usage >&2; exit 1 ;;
	esac
done
shift $((OPTIND - 1))

[ $# -ge 1 ] || { echo "usage: $0 [-t SECONDS] [-w DEGREES] [-n] [-q] <file.mp4>" >&2; exit 1; }
FILE=$(readlink -f "$1")
[ -f "$FILE" ] || { echo "does not exist: $FILE" >&2; exit 1; }

# play360.sh lives with the rest of the VR stack, not with this package. The repo comes FIRST:
# the copies under ~/vr are regular files (not symlinks) and go stale while the other session
# works on reverb-g2. ~/vr is only a fallback.
for cand in "${PLAY360:-}" "$HOME/Documents/reverb-g2/scripts/play360.sh" \
            "$HOME/Documents/reverb-g2-linux/scripts/play360.sh" \
            "$HOME/vr/play360.sh" "$HOME/Documents/linux_vr_base/play360.sh"; do
	[ -n "$cand" ] && [ -x "$cand" ] && { PLAY360="$cand"; break; }
done
if [ -z "${PLAY360:-}" ] || [ ! -x "${PLAY360:-}" ]; then
	echo "can't find play360.sh (reverb-g2 project). Pass it with PLAY360=/path/play360.sh" >&2
	exit 1
fi

command -v ffprobe >/dev/null || { echo "ffprobe not found" >&2; exit 1; }

IFS=, read -r W H < <(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
	-of csv=p=0 "$FILE")
[ -n "${W:-}" ] && [ -n "${H:-}" ] || { echo "ffprobe couldn't read $FILE" >&2; exit 1; }

SIDE=$(ffprobe -v error -select_streams v:0 -show_streams -of flat "$FILE" | grep -c "Spherical Mapping")
NAME=$(basename "$FILE" | tr '[:upper:]' '[:lower:]')

# What we tell the player. We only force it where its own detection fails; where it gets it
# right, we let it work (and the MODE: banner then serves as an independent check).
FLAGS=()
case "$NAME" in
	*vr180*|*360*) MODO="VR180 (player's own detection)" ;;
	*)
		if [ "$SIDE" -gt 0 ]; then
			MODO="spherical per container metadata"
		else
			# Flat. Stereo layout from the filename; if the name says nothing, from proportions.
			case "$NAME" in
				*sbs*|*_lr*) EYE=sbs ;;
				*_tb*|*_ou*) EYE=tb ;;
				*) EYE=mono ;;
			esac
			FLAGS+=("-p" "flat" "-e" "$EYE")
			MODO="flat $EYE (forced: no metadata, the aspect ratio would read as VR180)"
		fi
		;;
esac

# Virtual screen width. The player applies it horizontally and derives the height from the
# aspect ratio, so a vertical 9:16 clip at the default 70 degrees ends up over 100 degrees
# tall: more than the headset's own FOV. We pick the width that keeps the height around 75
# degrees, capped at the usual 70 for landscape material.
#
# NOTE: this number also scales the 3D effect. stereo3d.py's disparity is a fraction of image
# width (--max-disp), so the ANGULAR disparity ~= max-disp * width_in_degrees. With
# --max-disp 0.022 and 47 degrees that's ~1.0 degree of total range: comfortable. Doubling the
# screen width doubles the 3D effect and the eye strain, without reconverting anything.
if [ ${#FLAGS[@]} -gt 0 ] && [ -z "$SCREEN_FOV" ]; then
	PER_EYE_W=$W
	[ "${EYE:-mono}" = "sbs" ] && PER_EYE_W=$((W / 2))
	PER_EYE_H=$H
	[ "${EYE:-mono}" = "tb" ] && PER_EYE_H=$((H / 2))
	SCREEN_FOV=$(awk -v w="$PER_EYE_W" -v h="$PER_EYE_H" 'BEGIN {
		a = (h > 0) ? w / h : 1.777
		fov = 2 * atan2(0.7673 * a, 1) * 57.29578      # target height: 75 degrees
		if (fov > 70) fov = 70
		printf "%.0f", fov
	}')
fi
[ -n "$SCREEN_FOV" ] && FLAGS+=("-w" "$SCREEN_FOV")
[ -n "$SECONDS_TO_RUN" ] && FLAGS+=("-t" "$SECONDS_TO_RUN")

echo "File    : $FILE  (${W}x${H})"
echo "Mode    : $MODO"
[ -n "$SCREEN_FOV" ] && echo "Screen  : ${SCREEN_FOV} degrees of apparent width"
echo "Command : $PLAY360 ${FLAGS[*]} ${EXTRA[*]} $FILE"
echo

if [ "$DRY" = "1" ]; then
	echo "(-n: not launching anything)"
	exit 0
fi

if ! pgrep -f "targets/service/monado[-]service" >/dev/null; then
	echo "Monado isn't running. Bring up the stack first:  ~/Documents/reverb-g2/scripts/jack-in-wayland.sh 2" >&2
	exit 1
fi

echo "Check the player's MODE: banner before drawing conclusions from what you see."
exec "$PLAY360" "${FLAGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} "$FILE"
