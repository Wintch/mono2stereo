#!/usr/bin/env python3
"""
stereo3d.py - Convierte un video 2D monocular en estereoscopico.

Pipeline:
  1. Decodifica el video con ffmpeg.
  2. Estima profundidad inversa por frame con Depth Anything V2.
  3. Normaliza con percentiles suavizados temporalmente (mata el parpadeo).
  4. Sintetiza par estereo por DIBR: warp hacia adelante con z-buffer + relleno.
  5. Reencoda con ffmpeg, arrastrando el audio original.

Formatos de salida: sbs, sbs-half, tb, anaglyph, vr180.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


# --------------------------------------------------------------------------
# E/S de video
# --------------------------------------------------------------------------

def probe(path):
    """Devuelve (ancho, alto, fps, n_frames) del primer stream de video."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    n = int(st.get("nb_frames") or 0)
    if not n:  # algunos contenedores no lo traen; lo derivamos de la duracion
        dur = float(json.loads(out)["format"].get("duration", 0))
        n = int(dur * fps)
    return int(st["width"]), int(st["height"]), fps, n


def frame_reader(path, w, h, scale_w=None):
    """Itera frames BGR uint8, opcionalmente reescalados a scale_w de ancho.

    El alto escalado se lo pasamos explicito al filtro (scale=W:H), no via
    'scale=W:-2'. El -2 le deja el redondeo a ffmpeg, y su formula no siempre
    coincide con la nuestra (round(h*w_new/w)//2*2): en aspectos que no dividen
    parejo pueden diferir en un par de filas (medido: 720x1280->480 da 852 acá
    contra 854 de ffmpeg). Esa diferencia desalinea cada lectura del pipe raw
    con el tamano real de frame que ffmpeg produce, y el corrimiento se
    acumula frame a frame -- se ve como la imagen "rodando" verticalmente,
    cada vez peor, horneado en el archivo de salida. Forzar el alto exacto
    saca la ambiguedad: ffmpeg escala a lo que le pedimos, sin adivinar.
    """
    ow, oh = (scale_w, int(round(h * scale_w / w)) // 2 * 2) if scale_w and scale_w != w else (w, h)
    vf = ["-vf", f"scale={ow}:{oh}"] if scale_w and scale_w != w else []
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), *vf,
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)
    nbytes = ow * oh * 3
    try:
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            # bytearray para que el array salga escribible (frombuffer da read-only)
            yield np.frombuffer(bytearray(buf), np.uint8).reshape(oh, ow, 3)
    finally:
        # al cortar antes de tiempo (--frames) el decoder recibe SIGPIPE; lo
        # matamos nosotros para no ensuciar la salida con errores de muxer
        if p.poll() is None:
            p.terminate()
        p.stdout.close()
        p.wait()


def open_writer(out_path, w, h, fps, crf):
    """
    Abre un ffmpeg que consume rawvideo BGR por stdin y codifica SOLO video (sin
    audio, sin segundo input). El audio se pega despues con mux_audio().

    Por que separado: un ffmpeg con dos inputs (el pipe lento de frames + el archivo
    original para el audio) mas '-shortest' acumula RAM sin limite mientras el
    productor de frames sea mas lento que el consumo del encoder -- confirmado con un
    experimento controlado (tools sueltos, 2026-08-06): a 1280x720 con audio+shortest
    quedaba en ~300MB de working set incluso en una prueba de 40s; en produccion a 4K
    esto llego a 6-9GB de RSS y tiro el sistema por OOM, tanto con libx264 (medium y
    fast) como con NVENC. Sin el segundo input ni -shortest, el mismo test quedo en
    ~47MB estable. La causa exacta parece ser como ffmpeg interlava/buferea paquetes
    de dos inputs con backpressure interno; separar el muxeo de audio lo evita del
    todo, ademas de que el remux final con -c copy es casi instantaneo.
    """
    nvenc = "h264_nvenc" if w <= 4096 else "hevc_nvenc"
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-",
           "-c:v", nvenc, "-preset", "p5", "-rc", "vbr", "-cq", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10**8)


def mux_audio(video_path, src_path, out_path):
    """Pega el audio de src_path (si tiene) al video ya codificado, con -c copy
    (remux, no reencodea nada -- rapido). Si src_path no tiene audio, el resultado
    queda igual al video de entrada."""
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-i", str(video_path), "-i", str(src_path),
           "-map", "0:v", "-map", "1:a?", "-c", "copy", "-movflags", "+faststart",
           str(out_path)]
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------
# Profundidad
# --------------------------------------------------------------------------

class DepthEstimator:
    """Depth Anything V2. Devuelve profundidad INVERSA (mayor = mas cerca)."""

    SIZES = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }

    @classmethod
    def resolve(cls, size, model_path=None):
        """Prefiere pesos locales; si no hay, cae al repo de Hugging Face."""
        if model_path:
            return str(model_path)
        local = Path(__file__).parent / "models" / cls.SIZES[size].split("/")[-1]
        if (local / "config.json").exists():
            return str(local)
        return cls.SIZES[size]

    def __init__(self, size="base", device="cuda", fp16=True, model_path=None):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        repo = self.resolve(size, model_path)
        self.device = device
        self.dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            repo, torch_dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def forward_tensor(self, bgr):
        """Como __call__, pero se queda en GPU (float32 HxW). La usa el pipeline
        de produccion en stereo3d.py para no bajar la profundidad a CPU antes de
        normalizarla y calcular la disparidad (ver DepthNormalizer.call_tensor y
        make_stereo_from_tensor)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # device=self.device: este DPTImageProcessor (transformers >= backend torchvision)
        # sube el tensor antes de resize/rescale/normalize, asi que las tres corren en GPU
        # en vez de CPU (punto 5 del plan de optimizacion, ver NOTES.md).
        inp = self.proc(images=rgb, return_tensors="pt", device=self.device)
        px = inp["pixel_values"].to(self.device, self.dtype)
        pred = self.model(pixel_values=px).predicted_depth  # (1, h, w)
        pred = torch.nn.functional.interpolate(
            pred[:, None].float(), size=bgr.shape[:2],
            mode="bicubic", align_corners=False)[0, 0]
        return pred

    def __call__(self, bgr):
        """bgr uint8 HxWx3 -> float32 HxW de profundidad inversa, en CPU/numpy.
        Interfaz estable: la usan varios scripts de tools/ (ver README_AGENTE.md)."""
        return self.forward_tensor(bgr).cpu().numpy()


class DepthNormalizer:
    """
    Depth Anything es invariante a escala: cada frame sale con su propio rango,
    lo que produce parpadeo al normalizar frame a frame. Suavizamos los
    percentiles (no el mapa) con EMA: estabiliza sin generar ghosting.
    """

    def __init__(self, alpha=0.1, lo_pct=1.0, hi_pct=99.0):
        self.alpha, self.lo_pct, self.hi_pct = alpha, lo_pct, hi_pct
        self.lo = self.hi = None

    def __call__(self, d):
        lo = float(np.percentile(d, self.lo_pct))
        hi = float(np.percentile(d, self.hi_pct))
        self._update_ema(lo, hi)
        rng = max(self.hi - self.lo, 1e-6)
        return np.clip((d - self.lo) / rng, 0.0, 1.0).astype(np.float32)

    def _update_ema(self, lo, hi):
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            a = self.alpha
            self.lo = (1 - a) * self.lo + a * lo
            self.hi = (1 - a) * self.hi + a * hi

    def call_tensor(self, d_t):
        """Como __call__, pero d_t es un tensor GPU y el percentil se calcula ahi
        (sobre 1 de cada 16 pixeles: alcanza para estabilizar y evita el limite de
        torch.quantile en tensores grandes). Devuelve un tensor GPU."""
        sample = d_t.reshape(-1)[::16]
        lo = torch.quantile(sample, self.lo_pct / 100.0).item()
        hi = torch.quantile(sample, self.hi_pct / 100.0).item()
        self._update_ema(lo, hi)
        rng = max(self.hi - self.lo, 1e-6)
        return ((d_t - self.lo) / rng).clamp(0.0, 1.0)


# --------------------------------------------------------------------------
# Sintesis estereo (DIBR)
# --------------------------------------------------------------------------

def warp_eye(img_t, disp_t, sign, depth_t):
    """
    Warp hacia adelante de una vista. Resuelve oclusiones con z-buffer:
    ante dos origenes que caen en el mismo destino, gana el mas cercano.

    img_t   (H,W,3) float32 en GPU
    disp_t  (H,W)   desplazamiento en pixeles (magnitud media, sin signo)
    sign    +1 para ojo izquierdo, -1 para el derecho
    depth_t (H,W)   profundidad normalizada, 1 = mas cerca

    Devuelve (imagen_warpeada, mascara_de_huecos).
    """
    H, W, _ = img_t.shape
    dev = img_t.device

    xs = torch.arange(W, device=dev).view(1, W).expand(H, W)
    ys = torch.arange(H, device=dev).view(H, 1).expand(H, W)

    tgt = torch.round(xs.float() + sign * disp_t).long()
    valid = (tgt >= 0) & (tgt < W)
    tgt = tgt.clamp(0, W - 1)

    flat = (ys * W + tgt).reshape(-1)
    d = depth_t.reshape(-1)
    v = valid.reshape(-1)

    # z-buffer: profundidad maxima (= mas cercano) que llega a cada destino
    zbuf = torch.full((H * W,), -1.0, device=dev)
    zbuf.scatter_reduce_(0, flat[v], d[v], reduce="amax", include_self=True)

    # solo escribe el origen que gano el z-buffer en su destino
    wins = v & (d >= zbuf.gather(0, flat) - 1e-6)

    out = torch.zeros((H * W, 3), device=dev)
    filled = torch.zeros((H * W,), dtype=torch.bool, device=dev)
    out[flat[wins]] = img_t.reshape(-1, 3)[wins]
    filled[flat[wins]] = True

    return out.reshape(H, W, 3), (~filled).reshape(H, W)


def fill_holes(img, hole):
    """
    Rellena las desoclusiones. Telea sobre huecos ya pequenos gracias al blur.

    Es la implementacion original y quedo como linea base: la usa perfil.py y se
    puede pedir con --fill telea. Para produccion esta fill_holes_directional,
    que es mas correcta y ~300x mas barata; ver la explicacion alla.
    """
    if not hole.any():
        return img
    m = (hole.astype(np.uint8)) * 255
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)


def _sweep_from_left(img_t, valid):
    """
    Para cada pixel copia el ultimo valido que tenga a su izquierda (o el propio,
    si ya lo es). Es un cummax sobre el indice de columna: una pasada, sin bucles.

    Devuelve (imagen, alcanzado); 'alcanzado' es False donde no habia ningun
    pixel valido a la izquierda, o sea contra el borde del cuadro.
    """
    H, W, _ = img_t.shape
    idx = torch.arange(W, device=img_t.device).view(1, W).expand(H, W)
    src = torch.where(valid, idx, torch.full_like(idx, -1))
    src, _ = torch.cummax(src, dim=1)
    reached = src >= 0
    src = src.clamp(min=0).unsqueeze(-1).expand(H, W, 3)
    return torch.gather(img_t, 1, src), reached


def fill_holes_directional(img_t, hole_t, sign):
    """
    Rellena las desoclusiones copiando el fondo, sin difundir desde el objeto de
    adelante. Todo en GPU, sobre el tensor que ya devolvio warp_eye.

    Por que no alcanza con inpaint: al warpear el ojo con signo 's' el primer
    plano se corre hacia 's' y destapa fondo del lado contrario. O sea que el
    hueco NO es un dano aleatorio en la imagen -- tiene fondo de un lado y sujeto
    del otro, siempre los mismos. Telea difunde desde todo el contorno, asi que
    arrastra el color del sujeto hacia adentro de una region que geometricamente
    es fondo: ese es el halo que se ve como "lluvia" pegada a los bordes
    (confirmado en el casco el 2026-08-05). Barrer desde el lado del fondo copia
    lo que corresponde, y de paso evita el ida y vuelta a CPU.
    """
    if not bool(hole_t.any()):
        return img_t

    valid = ~hole_t
    # Espejamos el ojo derecho para tener un solo caso: rellenar desde la izquierda.
    if sign < 0:
        img_t, valid = torch.flip(img_t, [1]), torch.flip(valid, [1])

    out, reached = _sweep_from_left(img_t, valid)

    # Contra el borde del cuadro no hay fondo de ese lado (los pixeles quedaron
    # fuera de la imagen original). Solo para esos se barre al reves: es el unico
    # caso donde no existe una eleccion geometricamente correcta.
    if not bool(reached.all()):
        back, _ = _sweep_from_left(torch.flip(out, [1]), torch.flip(reached, [1]))
        out = torch.where(reached.unsqueeze(-1), out, torch.flip(back, [1]))

    return torch.flip(out, [1]) if sign < 0 else out


def _synth_eyes(img_t, disp_t, sgn_t, depth_t, device, fill):
    """Warp + relleno para ambos ojos, ya con todo en tensores GPU. Comun a
    make_stereo (entrada numpy) y make_stereo_from_tensor (entrada GPU)."""
    eyes = []
    for s in (+1.0, -1.0):
        out_t, hole_t = warp_eye(img_t, disp_t * sgn_t, s, depth_t)
        if fill == "telea":
            out = out_t.clamp(0, 255).byte().cpu().numpy()
            eyes.append(fill_holes(out, hole_t.cpu().numpy()))
        else:
            out_t = fill_holes_directional(out_t, hole_t, s)
            eyes.append(out_t.clamp(0, 255).byte().cpu().numpy())
    return eyes  # [izquierdo, derecho]


def make_stereo(bgr, dn, max_disp, convergence, blur_sigma, device,
                fill="directional"):
    """
    dn: profundidad normalizada 0..1 (1 = mas cerca), numpy.

    Disparidad geometrica: x_izq - x_der = f*b/Z, o sea crece con la cercania.
    Restar 'convergence' fija el plano de pantalla (disparidad cero) a esa
    profundidad: lo mas cerca sale hacia el espectador, lo mas lejos se hunde.

    Interfaz estable (numpy de punta a punta): la usan varios scripts de
    tools/ (cmp_gt, cmp_vr180, ovda_test). El pipeline de produccion en
    stereo3d.py usa make_stereo_from_tensor, que hace el mismo calculo sin
    bajar nada a CPU antes de tiempo.
    """
    half = 0.5 * max_disp * (dn - convergence)

    # Suavizar la disparidad encoge muchisimo las desoclusiones. Es el mayor
    # golpe de calidad del pipeline; cuesta un poco de nitidez geometrica.
    if blur_sigma > 0:
        half = cv2.GaussianBlur(half, (0, 0),
                                sigmaX=blur_sigma, sigmaY=blur_sigma * 0.5)

    img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(device)
    disp_t = torch.from_numpy(np.abs(half)).to(device)
    sgn_t = torch.from_numpy(np.sign(half)).to(device)
    depth_t = torch.from_numpy(dn).to(device)

    return _synth_eyes(img_t, disp_t, sgn_t, depth_t, device, fill)


def _gaussian_kernel1d(sigma, device):
    radius = max(1, int(round(sigma * 3)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def gaussian_blur_gpu(x_t, sigma_x, sigma_y):
    """Blur separable en GPU, equivalente a cv2.GaussianBlur(ksize=(0,0)).
    x_t: (H,W) float32. Padding reflejado como el default de OpenCV."""
    if sigma_x <= 0:
        return x_t
    kx = _gaussian_kernel1d(sigma_x, x_t.device)
    ky = _gaussian_kernel1d(sigma_y, x_t.device)
    x = x_t[None, None]
    px = kx.numel() // 2
    x = torch.nn.functional.pad(x, (px, px, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, kx.view(1, 1, 1, -1))
    py = ky.numel() // 2
    x = torch.nn.functional.pad(x, (0, 0, py, py), mode="reflect")
    x = torch.nn.functional.conv2d(x, ky.view(1, 1, -1, 1))
    return x[0, 0]


def make_stereo_from_tensor(bgr, dn_t, max_disp, convergence, blur_sigma, device,
                            fill="directional"):
    """Igual que make_stereo, pero dn_t ya es un tensor GPU (de
    DepthNormalizer.call_tensor): la disparidad y el blur se calculan en GPU y
    solo bgr sube a la placa (puntos 2-4 del plan de optimizacion, ver NOTES.md)."""
    half_t = 0.5 * max_disp * (dn_t - convergence)
    if blur_sigma > 0:
        half_t = gaussian_blur_gpu(half_t, blur_sigma, blur_sigma * 0.5)

    img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(device)
    disp_t = half_t.abs()
    sgn_t = half_t.sign()

    return _synth_eyes(img_t, disp_t, sgn_t, dn_t, device, fill)


# --------------------------------------------------------------------------
# Empaquetado
# --------------------------------------------------------------------------

def build_vr180_maps(w, h, out_size, hfov_deg):
    """
    Proyecta el frame rectilineo sobre un lienzo equirectangular de 180x180.
    El video plano queda como una pantalla flotante dentro del casco.
    """
    u = (np.arange(out_size) + 0.5) / out_size
    v = (np.arange(out_size) + 0.5) / out_size
    lon = (u - 0.5) * np.pi          # -90..90 grados
    lat = (0.5 - v) * np.pi          # -90..90 grados
    lon, lat = np.meshgrid(lon, lat)

    x = np.cos(lat) * np.sin(lon)
    y = np.sin(lat)
    z = np.cos(lat) * np.cos(lon)

    f = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = (w / 2.0) + f * x / z
        my = (h / 2.0) - f * y / z
    behind = z <= 1e-6
    mx[behind] = -1
    my[behind] = -1
    return mx.astype(np.float32), my.astype(np.float32)


def pack(left, right, fmt, vr_maps=None):
    """Combina las dos vistas en el frame de salida."""
    h, w = left.shape[:2]
    if fmt == "sbs":
        return np.hstack([left, right])
    if fmt == "sbs-half":
        hw = w // 2
        return np.hstack([cv2.resize(left, (hw, h)), cv2.resize(right, (hw, h))])
    if fmt == "tb":
        hh = h // 2
        return np.vstack([cv2.resize(left, (w, hh)), cv2.resize(right, (w, hh))])
    if fmt == "anaglyph":
        # rojo-cian dubois simplificado: R del ojo izq, G/B del derecho
        out = right.copy()
        out[:, :, 2] = left[:, :, 2]
        return out
    if fmt == "vr180":
        mx, my = vr_maps
        el = cv2.remap(left, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        er = cv2.remap(right, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        return np.hstack([el, er])
    raise ValueError(f"formato desconocido: {fmt}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Convierte video 2D en estereoscopico 3D / VR180.")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--format", default="sbs-half",
                    choices=["sbs", "sbs-half", "tb", "anaglyph", "vr180"])
    ap.add_argument("--model", default="base",
                    choices=["small", "base", "large", "ovda-c16", "ovda-c8"])
    ap.add_argument("--model-path", default=None,
                    help="ruta a pesos locales (por defecto busca ./models/, "
                         "y si no descarga de Hugging Face)")
    ap.add_argument("--width", type=int, default=None,
                    help="reescalar el ancho de entrada (baja VRAM y acelera)")
    ap.add_argument("--max-disp", type=float, default=0.022,
                    help="disparidad maxima como fraccion del ancho (0.015-0.035)")
    ap.add_argument("--convergence", type=float, default=0.4,
                    help="0=todo sale de la pantalla, 1=todo se hunde")
    ap.add_argument("--disp-blur", type=float, default=None,
                    help="sigma del suavizado de disparidad en px (def: ancho*0.006)")
    ap.add_argument("--depth-ema", type=float, default=0.1,
                    help="suavizado temporal de la normalizacion (menor = mas estable)")
    ap.add_argument("--fill", default="directional", choices=["directional", "telea"],
                    help="relleno de desoclusiones: directional (GPU, copia el fondo) "
                         "o telea (cv2.inpaint, el original: mas lento y deja halo)")
    ap.add_argument("--vr-size", type=int, default=1920, help="lado por ojo en vr180")
    ap.add_argument("--vr-fov", type=float, default=65.0, help="FOV horizontal asumido")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--frames", type=int, default=0, help="solo N frames (prueba)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"no existe: {args.input}")

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("[!] sin CUDA, usando CPU (va a ser lento)", file=sys.stderr)

    w0, h0, fps, n0 = probe(args.input)
    w = args.width or w0
    h = int(round(h0 * w / w0)) // 2 * 2 if w != w0 else h0
    total = min(n0, args.frames) if args.frames else n0

    out = args.output or args.input.with_name(
        f"{args.input.stem}_{args.format}.mp4")

    max_disp_px = args.max_disp * w
    blur = args.disp_blur if args.disp_blur is not None else w * 0.006

    is_ovda = args.model.startswith("ovda")
    print(f"entrada   {w0}x{h0} @ {fps:.2f}fps, {n0} frames")
    print(f"proceso   {w}x{h}, modelo={args.model}, device={device}")
    if not is_ovda:
        print(f"pesos     {DepthEstimator.resolve(args.model, args.model_path)}")
    print(f"estereo   disp_max={max_disp_px:.1f}px  conv={args.convergence}  "
          f"blur={blur:.1f}px  fill={args.fill}")
    print(f"salida    {out}  [{args.format}]")

    if is_ovda:
        from ovda_depth import OVDADepthEstimator
        depth = OVDADepthEstimator(args.model, device, fp16=not args.fp32)
    else:
        depth = DepthEstimator(args.model, device, fp16=not args.fp32,
                               model_path=args.model_path)
    norm = DepthNormalizer(alpha=args.depth_ema)

    vr_maps = build_vr180_maps(w, h, args.vr_size, args.vr_fov) if args.format == "vr180" else None

    probe_frame = pack(np.zeros((h, w, 3), np.uint8),
                       np.zeros((h, w, 3), np.uint8), args.format, vr_maps)
    oh, ow = probe_frame.shape[:2]
    video_only = out.with_name(out.stem + ".video_only" + out.suffix)
    writer = open_writer(video_only, ow, oh, fps, args.crf)

    try:
        for i, bgr in enumerate(frame_reader(args.input, w0, h0,
                                             scale_w=w if w != w0 else None)):
            if args.frames and i >= args.frames:
                break
            if is_ovda:
                dn = norm(depth(bgr))
                left, right = make_stereo(bgr, dn, max_disp_px, args.convergence,
                                          blur, device, args.fill)
            else:
                dn_t = norm.call_tensor(depth.forward_tensor(bgr))
                left, right = make_stereo_from_tensor(
                    bgr, dn_t, max_disp_px, args.convergence, blur, device, args.fill)
            writer.stdin.write(pack(left, right, args.format, vr_maps).tobytes())
            if i % 10 == 0 or i + 1 == total:
                print(f"\r  frame {i+1}/{total}", end="", flush=True)
    finally:
        print()
        writer.stdin.close()
        writer.wait()

    mux_audio(video_only, args.input, out)
    video_only.unlink()

    print(f"listo -> {out}")
    if args.format == "vr180":
        print("para que un visor lo reconozca como VR180, inyecta metadata:")
        print("  https://github.com/google/spatial-media")


if __name__ == "__main__":
    main()
