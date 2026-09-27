#!/bin/bash
# ver-en-casco.sh - reproduce una salida de stereo3d.py en el HP Reverb G2.
#
#   ./tools/ver-en-casco.sh out/short_sbs.mp4          elige solo los flags correctos
#   ./tools/ver-en-casco.sh -n out/short_sbs.mp4       solo imprime el comando (sin casco)
#   ./tools/ver-en-casco.sh -w 60 out/short_sbs.mp4    pantalla virtual mas ancha = mas 3D
#   ./tools/ver-en-casco.sh -t 30 out/short_vr180_meta.mp4
#
# Es un envoltorio de play360.sh (proyecto reverb-g2-linux). Existe por una sola razon: el
# player adivina la proyeccion por metadata -> nombre de archivo -> aspect ratio, y con las
# salidas de stereo3d.py esa cadena falla en un caso concreto y de forma silenciosa:
#
#   short_sbs.mp4 es 2160x1920, o sea 1080x1920 por ojo (aspect 0,56). El nombre dice "sbs",
#   asi que el player acierta el empaquetado, pero al no haber metadata de proyeccion cae al
#   aspect ratio, y 0,56 por ojo lo lee como VR180 half-equirect. Resultado: el video plano
#   envuelto sobre una semiesfera de 180 grados. Se ve "raro pero plausible", que es
#   justamente el modo de falla caro cuando ya tenes el casco puesto.
#
# Con --format vr180 no hace falta nada de esto: spatial-media escribe st3d + sv3d/equi y el
# player lo detecta solo (comprobado en el archivo: st3d=2 left-right, equi bounds 0/0/,25/,25
# -> ffmpeg lo entrega como "tiled equirectangular" -> HalfEquirect180 + SideBySide).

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

[ $# -ge 1 ] || { echo "usage: $0 [-t SEGUNDOS] [-w GRADOS] [-n] [-q] <archivo.mp4>" >&2; exit 1; }
FILE=$(readlink -f "$1")
[ -f "$FILE" ] || { echo "no existe: $FILE" >&2; exit 1; }

# play360.sh vive con el resto del stack VR, no con este paquete. El repo va PRIMERO:
# las copias de ~/vr son regulares (no symlinks) y quedan viejas cuando la otra sesion
# trabaja en reverb-g2. ~/vr queda solo como fallback.
for cand in "${PLAY360:-}" "$HOME/Documents/reverb-g2/scripts/play360.sh" \
            "$HOME/Documents/reverb-g2-linux/scripts/play360.sh" \
            "$HOME/vr/play360.sh" "$HOME/Documents/linux_vr_base/play360.sh"; do
	[ -n "$cand" ] && [ -x "$cand" ] && { PLAY360="$cand"; break; }
done
if [ -z "${PLAY360:-}" ] || [ ! -x "${PLAY360:-}" ]; then
	echo "no encuentro play360.sh (proyecto reverb-g2). Pasalo con PLAY360=/ruta/play360.sh" >&2
	exit 1
fi

command -v ffprobe >/dev/null || { echo "falta ffprobe" >&2; exit 1; }

IFS=, read -r W H < <(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
	-of csv=p=0 "$FILE")
[ -n "${W:-}" ] && [ -n "${H:-}" ] || { echo "ffprobe no pudo leer $FILE" >&2; exit 1; }

SIDE=$(ffprobe -v error -select_streams v:0 -show_streams -of flat "$FILE" | grep -c "Spherical Mapping")
NAME=$(basename "$FILE" | tr '[:upper:]' '[:lower:]')

# Que le decimos al player. Solo forzamos donde su deteccion falla; donde acierta, la dejamos
# trabajar (y asi el banner MODO: sirve de verificacion independiente).
FLAGS=()
case "$NAME" in
	*vr180*|*360*) MODO="VR180 (deteccion propia del player)" ;;
	*)
		if [ "$SIDE" -gt 0 ]; then
			MODO="esferico segun metadata del contenedor"
		else
			# Plano. Estereo por nombre; si el nombre no dice nada, por proporciones.
			case "$NAME" in
				*sbs*|*_lr*) EYE=sbs ;;
				*_tb*|*_ou*) EYE=tb ;;
				*) EYE=mono ;;
			esac
			FLAGS+=("-p" "flat" "-e" "$EYE")
			MODO="plano $EYE (forzado: sin metadata, el aspect ratio lo leeria como VR180)"
		fi
		;;
esac

# Ancho de la pantalla virtual. El player lo aplica horizontal y deduce el alto por la
# proporcion, asi que un vertical 9:16 con los 70 grados por defecto queda de mas de 100
# grados de alto: mas que el FOV del casco. Elegimos el ancho que deja el alto en ~75 grados,
# con tope en los 70 de siempre para material apaisado.
#
# OJO: este numero tambien escala el 3D. La disparidad de stereo3d.py es una fraccion del
# ancho de imagen (--max-disp), asi que la disparidad ANGULAR ~= max-disp * ancho_en_grados.
# Con --max-disp 0.022 y 47 grados son ~1,0 grado de rango total: comodo. Duplicar el ancho de
# pantalla duplica el efecto 3D y la fatiga, sin reconvertir nada.
if [ ${#FLAGS[@]} -gt 0 ] && [ -z "$SCREEN_FOV" ]; then
	PER_EYE_W=$W
	[ "${EYE:-mono}" = "sbs" ] && PER_EYE_W=$((W / 2))
	PER_EYE_H=$H
	[ "${EYE:-mono}" = "tb" ] && PER_EYE_H=$((H / 2))
	SCREEN_FOV=$(awk -v w="$PER_EYE_W" -v h="$PER_EYE_H" 'BEGIN {
		a = (h > 0) ? w / h : 1.777
		fov = 2 * atan2(0.7673 * a, 1) * 57.29578      # alto objetivo: 75 grados
		if (fov > 70) fov = 70
		printf "%.0f", fov
	}')
fi
[ -n "$SCREEN_FOV" ] && FLAGS+=("-w" "$SCREEN_FOV")
[ -n "$SECONDS_TO_RUN" ] && FLAGS+=("-t" "$SECONDS_TO_RUN")

echo "Archivo : $FILE  (${W}x${H})"
echo "Modo    : $MODO"
[ -n "$SCREEN_FOV" ] && echo "Pantalla: ${SCREEN_FOV} grados de ancho aparente"
echo "Comando : $PLAY360 ${FLAGS[*]} ${EXTRA[*]} $FILE"
echo

if [ "$DRY" = "1" ]; then
	echo "(-n: no se lanza nada)"
	exit 0
fi

if ! pgrep -f "targets/service/monado[-]service" >/dev/null; then
	echo "Monado no esta corriendo. Levantá el stack primero:  ~/Documents/reverb-g2/scripts/jack-in-wayland.sh 2" >&2
	exit 1
fi

echo "Verificá el banner MODO: del player antes de sacar conclusiones de lo que veas."
exec "$PLAY360" "${FLAGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} "$FILE"
