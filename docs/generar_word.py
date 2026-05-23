# Genera Programacion_Gerard.docx con la seccion de Programacion del articulo.
# Uso: .venv/Scripts/python.exe docs/generar_word.py

import os
from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(DOCS_DIR, "Programacion_Gerard.docx")

GRAY = RGBColor(0x55, 0x55, 0x55)
BLACK = RGBColor(0x00, 0x00, 0x00)
DARK = RGBColor(0x33, 0x33, 0x33)

DIAGRAMS_DIR = os.path.join(DOCS_DIR, "diagramas")


def set_cell_shading(cell, color_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    tc_pr.append(shd)


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = BLACK
    return h


def add_para(doc, text, italic=False, bold=False, size=11, color=None, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.italic = italic
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    if align is not None:
        p.alignment = align
    return p


def add_todo(doc, text):
    """Marca una seccion pendiente de investigacion."""
    p = doc.add_paragraph()
    run = p.add_run("[PENDIENTE] ")
    run.bold = True
    run.font.color.rgb = BLACK
    run.font.size = Pt(11)
    run2 = p.add_run(text)
    run2.italic = True
    run2.font.color.rgb = GRAY
    run2.font.size = Pt(11)
    return p


def add_image(doc, filename, width_inches=6.0, caption=None):
    """Inserta un PNG de docs/diagramas centrado en el documento."""
    path = os.path.join(DIAGRAMS_DIR, filename)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width_inches))
    if caption:
        add_caption(doc, caption)


def add_code(doc, code, lang_hint=None):
    """Bloque de codigo en monospace con sombreado gris claro."""
    p = doc.add_paragraph()
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F2F2")
    p_pr.append(shd)
    run = p.add_run(code)
    run.font.name = "Consolas"
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    return p


def add_bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def add_numbered(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Number")


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.autofit = False

    # encabezados
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        run = hdr_cells[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(10.5)
        set_cell_shading(hdr_cells[i], "333333")
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # filas
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(10)

    if col_widths:
        for r in range(len(table.rows)):
            for c, w in enumerate(col_widths):
                table.rows[r].cells[c].width = w

    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = GRAY
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


# =============================================================================
# CONSTRUCCION DEL DOCUMENTO
# =============================================================================
doc = Document()

# Estilos base
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# Margenes
for section in doc.sections:
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)


# -----------------------------------------------------------------------------
# Portada
# -----------------------------------------------------------------------------
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Sistema adaptativo de detección de somnolencia\n"
                    "mediante visión por computadora en condiciones de baja iluminación")
run.bold = True
run.font.size = Pt(16)
run.font.color.rgb = BLACK

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("Sección de Programación — Gerard")
run.italic = True
run.font.size = Pt(12)
run.font.color.rgb = GRAY

doc.add_paragraph()  # espacio


# -----------------------------------------------------------------------------
# Resumen de la seccion
# -----------------------------------------------------------------------------
add_heading(doc, "Resumen de la sección", level=1)
add_para(
    doc,
    "Esta sección documenta el componente de programación del sistema propuesto. "
    "Se describe la arquitectura del código, el diagrama funcional del pipeline "
    "completo, la aplicabilidad de cada métrica investigada dentro del programa, "
    "el detalle de los módulos implementados y el plan de pruebas. El sistema "
    "está estructurado bajo una arquitectura modular orientada a tiempo real "
    "sobre hardware de recursos limitados, e integra tres niveles de "
    "adaptabilidad: a nivel de pipeline (qué bloque de realce ejecutar), a nivel "
    "de parámetro (intensidad del realce gamma) y a nivel interno del modelo "
    "(número de iteraciones del bucle de corrección de LiteIE)."
)


# =============================================================================
# 1. DIAGRAMA DEL CODIGO
# =============================================================================
add_heading(doc, "1. Diagrama del código", level=1)

add_para(
    doc,
    "El sistema se estructura como una tubería (pipeline) de tres bloques "
    "principales —captura, realce adaptativo y análisis facial— conectados "
    "secuencialmente. La adaptabilidad se concentra en el bloque de realce: "
    "una etapa previa de evaluación de iluminación decide cuál de tres "
    "tratamientos aplicar a cada fotograma. La salida del análisis facial "
    "alimenta la lógica de detección de somnolencia, que dispara la alarma "
    "cuando se cumple el criterio temporal de fatiga."
)

add_heading(doc, "1.1 Pipeline general", level=2)
add_image(doc, "01_pipeline.png", width_inches=5.2,
          caption="Figura 1. Pipeline general del sistema adaptativo.")
add_para(doc, "Las etapas del pipeline son:")
add_numbered(doc, [
    "Captura: cv2.VideoCapture(0) entrega un fotograma BGR uint8 de tamaño "
    "H × W × 3 por cada iteración del bucle.",
    "Evaluación de iluminación: el frame se convierte a escala de grises y "
    "se calcula la media de luminancia. Adicionalmente, en eval_iluminacion.py "
    "se computan desviación estándar y porcentaje de píxeles oscuros para "
    "diagnóstico en pantalla.",
    "Clasificación: la media se compara contra dos umbrales (UMBRAL_BAJO = 80, "
    "UMBRAL_MEDIO = 130) y se asigna una de tres clases: BIEN, MODERADA o "
    "CRITICA.",
    "Realce adaptativo: el frame se enruta según la clase. BIEN no aplica "
    "realce, MODERADA aplica corrección gamma con LUT precalculada, CRITICA "
    "aplica la red neuronal LiteIE.",
    "Detección facial: MediaPipe FaceMesh procesa el frame realzado y devuelve "
    "468 puntos faciales (con refine_landmarks=True).",
    "Cálculo de EAR: se extraen 6 puntos por cada ojo y se calcula el Eye "
    "Aspect Ratio promedio entre ojo izquierdo y derecho.",
    "Suavizado: media móvil de 5 muestras para mitigar jitter cuadro a cuadro.",
    "Contador de somnolencia: si EAR < UMBRAL_EAR (0.18), incrementa un "
    "contador; si está por encima, lo reinicia.",
    "Alarma: cuando el contador supera FRAMES_CERRADOS (20 frames, ≈ 0.7 s a "
    "30 FPS), se dibuja la alerta de somnolencia sobre el frame.",
    "Visualización: cv2.imshow con overlay de clase de luz, brillo, gamma "
    "aplicado, EAR y alerta cuando aplica. Bucle termina con 'q' o ESC.",
])

add_heading(doc, "1.2 Decisión adaptativa: bandas de iluminación", level=2)
add_para(
    doc,
    "La media del canal gris (rango 0–255) es el discriminador principal "
    "porque resume en un solo escalar la capacidad de MediaPipe FaceMesh para "
    "localizar landmarks faciales. Los umbrales actuales son valores iniciales "
    "del prototipo y deben recalibrarse contra la cámara y entorno reales."
)
add_table(
    doc,
    headers=["Clase", "Rango media", "Realce", "Costo aprox.", "Justificación"],
    rows=[
        ["BIEN", "≥ 130", "Ninguno", "0 ms",
         "FaceMesh ya detecta correctamente"],
        ["MODERADA", "80 – 130", "Gamma adaptativa (LUT)", "< 1 ms",
         "Corrección barata suficiente para recuperar EAR"],
        ["CRITICA", "< 80", "LiteIE (red neuronal)", "15 – 40 ms",
         "Solo aquí compensa pagar el costo del modelo"],
    ],
)
add_caption(doc, "Tabla 1. Bandas de iluminación y nivel de realce aplicado.")

add_heading(doc, "1.3 Lógica de gamma adaptativa", level=2)
add_para(
    doc,
    "El valor de gamma se interpola linealmente en función del brillo medio "
    "del frame: a brillo 0 corresponde GAMMA_MIN = 0.4 (aclarado máximo), a "
    "brillo 128 o superior corresponde GAMMA_MAX = 1.0 (sin cambio). La "
    "fórmula es:"
)
add_code(doc, "t      = clip(brillo_medio / 128, 0, 1)\n"
              "gamma  = 0.4 + (1.0 - 0.4) * t\n"
              "tabla[i] = ((i/255) ** (1/gamma)) * 255   # LUT de 256 entradas\n"
              "frame_corregido = cv2.LUT(frame, tabla)")
add_para(
    doc,
    "La LUT precalculada evita evaluar pow() por píxel: cv2.LUT resuelve el "
    "frame completo en una pasada vectorizada en C, manteniendo el costo "
    "computacional debajo de un milisegundo."
)

add_heading(doc, "1.4 LiteIE — adaptabilidad interna del modelo", level=2)
add_image(doc, "02_liteie.png", width_inches=5.2,
          caption="Figura 2. Adaptabilidad interna de LiteIE.")
add_para(
    doc,
    "LiteIE es una red diminuta (58 parámetros) que aprende una curva de "
    "corrección por píxel y la aplica iterativamente. Lo interesante para esta "
    "propuesta es que la propia red es internamente adaptativa: el número de "
    "iteraciones del bucle de corrección lo decide el modelo en función del "
    "brillo promedio del frame de entrada, según un polinomio de grado 4 cuyos "
    "coeficientes son:"
)
add_code(doc, "coeffs = [10.6301, -49.3563, 193.9553, -507.2211, 582.7439]\n"
              "v = x.mean()\n"
              "if v < 0.1:\n"
              "    N = 8\n"
              "else:\n"
              "    N = clip(round(c0 + c1*v + c2*v^2 + c3*v^3 + c4*v^4), 1, 15)\n"
              "for _ in range(N):\n"
              "    x = x + curves * (x*x - x)")
add_table(
    doc,
    headers=["Brillo medio normalizado", "Iteraciones N"],
    rows=[
        ["< 0.1 (casi negro)", "8 (caso especial)"],
        ["≈ 0.3", "≈ 15"],
        ["≈ 0.5", "≈ 5"],
        ["≥ 0.6", "≈ 1"],
    ],
)
add_caption(doc, "Tabla 2. Iteraciones que ejecuta LiteIE según brillo de entrada.")

add_heading(doc, "1.5 Subpipeline EAR / somnolencia", level=2)
add_image(doc, "03_ear.png", width_inches=6.0,
          caption="Figura 3. Subpipeline de EAR y detección de somnolencia.")
add_para(
    doc,
    "Después del realce, el frame entra a MediaPipe FaceMesh. Se extraen seis "
    "puntos por ojo (índices establecidos en la literatura para el modelo de "
    "468 landmarks) y se calcula el EAR como cociente entre distancias "
    "verticales y horizontal del ojo:"
)
add_code(doc,
         "LEFT_EYE  = [33, 160, 158, 133, 153, 144]\n"
         "RIGHT_EYE = [362, 385, 387, 263, 373, 380]\n\n"
         "def calcular_EAR(puntos):\n"
         "    A = dist(puntos[1], puntos[5])   # vertical 1\n"
         "    B = dist(puntos[2], puntos[4])   # vertical 2\n"
         "    C = dist(puntos[0], puntos[3])   # horizontal\n"
         "    return (A + B) / (2.0 * C)\n\n"
         "ear_promedio = (calcular_EAR(izq) + calcular_EAR(der)) / 2.0")

add_para(
    doc,
    "Parámetros del clasificador de somnolencia:"
)
add_bullets(doc, [
    "UMBRAL_EAR = 0.18 — por debajo de este valor se considera ojo cerrado.",
    "FRAMES_CERRADOS = 20 — frames consecutivos requeridos para disparar la "
    "alarma (≈ 0.7 s a 30 FPS).",
    "Ventana de suavizado = 5 frames (media móvil), para evitar falsos "
    "positivos por jitter de un solo cuadro.",
])

add_heading(doc, "1.6 Adaptabilidad en tres niveles", level=2)
add_para(
    doc,
    "El sistema es adaptativo en tres niveles que conviene separar para no "
    "confundirlos:"
)
add_numbered(doc, [
    "Adaptabilidad de pipeline (sistema_adaptativo.py): el switch "
    "BIEN / MODERADA / CRITICA decide qué bloque ejecutar — el frame se "
    "enruta dinámicamente según la luminancia.",
    "Adaptabilidad de parámetro (mejora_gamma.py): dentro de la rama MODERADA, "
    "el valor de gamma no es fijo; se interpola entre 0.4 y 1.0 según el "
    "brillo exacto.",
    "Adaptabilidad interna del modelo (model.py): dentro de LiteIE, el número "
    "de iteraciones del bucle de corrección (1–15) lo elige la propia red en "
    "función del brillo del frame de entrada.",
])
add_para(
    doc,
    "Los tres niveles se componen: en luz crítica, el frame entra a LiteIE y "
    "además LiteIE corre más iteraciones internas que en luz semi-baja. En luz "
    "buena, ninguno de los tres mecanismos consume ciclos."
)


# =============================================================================
# 2. APLICABILIDAD DE LAS METRICAS INVESTIGADAS
# =============================================================================
add_heading(doc, "2. Aplicabilidad de las métricas investigadas", level=1)
add_para(
    doc,
    "Las métricas investigadas en la sección de investigación se materializan "
    "en el código de las siguientes formas. Se distinguen las métricas de "
    "calidad de imagen (que se usan para evaluar el realce contra una "
    "referencia), las métricas de costo computacional (que se usan para "
    "validar viabilidad en hardware embebido) y las métricas de somnolencia "
    "(que se usan en línea, frame a frame, para tomar decisiones)."
)

add_heading(doc, "2.1 Métricas de calidad de imagen", level=2)
add_table(
    doc,
    headers=["Métrica", "Archivo", "Función / Uso en el código"],
    rows=[
        ["PSNR", "evaluacion/eval_en.py", "calculate_psnr(target, ref): compara el frame "
         "realzado contra la imagen de referencia y devuelve dB. Se usa "
         "off-line sobre el dataset LOL en data/LOL/."],
        ["SSIM", "evaluacion/eval_en.py", "calculate_ssim(target, ref): similitud "
         "estructural con ventana gaussiana 11×11. Promedia el SSIM de cada "
         "canal RGB. Rango 0–1."],
        ["MSE", "evaluacion/eval_en.py (implícito)", "Base de la fórmula del PSNR: "
         "PSNR = 10·log10(255² / MSE). La función calculate_psnr no expone el "
         "MSE intermedio pero lo computa internamente."],
        ["LPIPS", "evaluacion/eval_en.py", "lpips.LPIPS(net='alex').forward(tens_ref, "
         "tens_res). Mide distancia perceptual usando características de "
         "AlexNet. Requiere CUDA en la versión actual."],
    ],
)
add_caption(doc, "Tabla 3. Aplicación de métricas de calidad en el código.")
add_para(
    doc,
    "Estas métricas se ejecutan en modo batch sobre el dataset de evaluación. "
    "El flujo es: (1) inferencia de LiteIE sobre data/test_data/, "
    "(2) comparación contra data/LOL/ que actúa como referencia ground-truth, "
    "(3) impresión de promedios. No se ejecutan en el pipeline en vivo porque "
    "no se dispone de imagen de referencia para video en tiempo real."
)

add_heading(doc, "2.2 Métricas de costo computacional", level=2)
add_table(
    doc,
    headers=["Métrica", "Archivo", "Uso"],
    rows=[
        ["Parámetros", "evaluacion/flops.py, evaluacion/test.py", "sum(p.numel() for p in "
         "net.parameters()) = 58. Validar tamaño del modelo."],
        ["MACs", "evaluacion/flops.py", "thop.profile(net, inputs=(x,)). Multiply-"
         "Accumulate por frame. Escala lineal con resolución."],
        ["FLOPs", "evaluacion/flops.py", "MACs × 2 (cada MAC son 2 operaciones de coma "
         "flotante). Métrica reportada en la literatura."],
        ["Tamaño en RAM", "evaluacion/flops.py", "params × 4 bytes (float32). "
         "Aproximadamente 232 bytes — despreciable."],
        ["Tiempo por frame", "evaluacion/test.py, evaluacion/eval_en.py", "time.time() alrededor "
         "del forward pass, con warmup del primer frame para no sesgar el "
         "promedio por la inicialización de CUDA."],
    ],
)
add_caption(doc, "Tabla 4. Métricas de costo computacional reportadas por el código.")

add_heading(doc, "2.3 Métricas de iluminación (en línea)", level=2)
add_table(
    doc,
    headers=["Métrica", "Archivo", "Uso"],
    rows=[
        ["Brillo medio", "propuesta/eval_iluminacion.py, propuesta/sistema_adaptativo.py",
         "np.mean(gray). Discriminador principal del switch adaptativo."],
        ["Desviación estándar", "propuesta/eval_iluminacion.py",
         "np.std(gray). Indicador complementario; alta σ con media baja sugiere "
         "iluminación bimodal."],
        ["% de píxeles oscuros", "propuesta/eval_iluminacion.py",
         "np.mean(gray < 50) * 100. Útil cuando la media engaña (escena con un "
         "foco brillante y mucho fondo negro)."],
        ["Histograma de luminancia", "[PENDIENTE]",
         "Analizar la forma completa del histograma (no solo la media) para "
         "detectar escenas con iluminación bimodal o contraluz fuerte."],
    ],
)
add_caption(doc, "Tabla 5. Métricas de iluminación calculadas en tiempo real.")

add_heading(doc, "2.4 Métricas de somnolencia", level=2)
add_table(
    doc,
    headers=["Métrica", "Archivo", "Uso"],
    rows=[
        ["EAR", "tutoriales/ear.py, pipelines/mejora_luz.py, "
         "pipelines/mejora_luz_video.py, propuesta/sistema_adaptativo.py",
         "calcular_EAR(puntos). Cuantifica apertura ocular; "
         "umbral 0.18 indica ojo cerrado."],
        ["MAR (Mouth Aspect Ratio)", "[NO IMPLEMENTADO]",
         "Detecta bostezos. Análogo al EAR pero sobre 6 puntos de la boca. "
         "Pendiente de integración."],
        ["Ángulos de Euler (pose de cabeza)", "[NO IMPLEMENTADO]",
         "Yaw / pitch / roll para detectar cabeceo. Requiere modelo de pose "
         "3D o solución analítica sobre landmarks 3D de FaceMesh."],
        ["FPS efectivo", "[PENDIENTE]",
         "No se ha medido aún. Se medirá con time.perf_counter al final del "
         "bucle, promediando sobre N frames."],
    ],
)
add_caption(doc, "Tabla 6. Métricas de detección de fatiga.")


# =============================================================================
# 3. PROGRAMACION DEL CODIGO
# =============================================================================
add_heading(doc, "3. Programación del código", level=1)

add_heading(doc, "3.1 Entorno y dependencias", level=2)
add_para(
    doc,
    "El proyecto se desarrolla en Python 3.11 (Windows). El entorno virtual "
    "está gestionado con uv y el manifiesto de dependencias se encuentra en "
    "requirements.txt. Las dependencias principales son:"
)
add_bullets(doc, [
    "torch 2.6.0 y torchvision 0.21.0 — definición y ejecución del modelo "
    "LiteIE.",
    "opencv-python 4.13 — captura de video, manipulación de imagen y LUT.",
    "mediapipe 0.10.14 — detección de landmarks faciales (FaceMesh).",
    "numpy 2.4.3 y Pillow 12.2 — manejo de imágenes y arrays.",
    "lpips 0.1.4 — distancia perceptual para evaluación.",
    "thop 0.1.1 — conteo de MACs y parámetros del modelo.",
    "python-docx 1.2 — generación de este documento.",
])

add_heading(doc, "3.2 Estructura del repositorio", level=2)
add_para(
    doc,
    "El repositorio está organizado en carpetas según el propósito de cada "
    "módulo: model.py y utils/ permanecen en la raíz porque son importados "
    "por scripts de varias categorías; el resto se agrupa en tutoriales, "
    "pipelines, propuesta, evaluación y docs."
)
add_image(doc, "04_modulos.png", width_inches=6.0,
          caption="Figura 4. Mapa de dependencias entre módulos.")
add_table(
    doc,
    headers=["Módulo", "Categoría", "Función"],
    rows=[
        ["model.py", "Núcleo (raíz)", "Define la clase LiteIE (red neuronal de "
         "58 parámetros) y su bucle iterativo de corrección."],
        ["utils/brightness.py", "Utilidad (raíz)", "calcular_brillo(frame): "
         "media del canal gris."],
        ["utils/enhancement.py", "Utilidad (raíz)", "aplicar_clahe(frame): "
         "ecualización de histograma adaptativa en espacio LAB."],
        ["propuesta/eval_iluminacion.py", "Prototipo propuesta", "Prueba "
         "aislada del clasificador de iluminación. Lee la cámara, calcula "
         "estadísticas y muestra la clase asignada."],
        ["propuesta/mejora_gamma.py", "Prototipo propuesta", "Prueba aislada "
         "del realce gamma adaptativo. Comparación lado a lado "
         "original/corregido."],
        ["propuesta/sistema_adaptativo.py", "Prototipo propuesta", "Integración "
         "completa: clasificador + gamma + LiteIE + FaceMesh + EAR + alarma."],
        ["pipelines/demo_clahe_liteie.py", "Demo", "Comparativo entre CLAHE y "
         "LiteIE real, controlado por umbral de brillo."],
        ["pipelines/mejora_luz.py", "Pipeline", "LiteIE en webcam en vivo + EAR "
         "+ alerta. Versión sin gating adaptativo (siempre aplica LiteIE)."],
        ["pipelines/mejora_luz_video.py", "Pipeline", "Igual que mejora_luz.py "
         "pero sobre archivo de video, con control de FPS."],
        ["evaluacion/test.py", "Evaluación", "Inferencia batch de LiteIE sobre "
         "dataset, con reporte de tiempos."],
        ["evaluacion/eval_en.py", "Evaluación", "Cálculo de PSNR, SSIM y LPIPS "
         "sobre los resultados de test.py."],
        ["evaluacion/flops.py", "Evaluación", "Reporte de MACs, FLOPs y "
         "parámetros del modelo con thop."],
        ["tutoriales/*.py", "Tutoriales", "Scripts cortos de práctica con "
         "OpenCV y MediaPipe (cámara, rostro, landmarks, ojos, EAR, "
         "somnolencia)."],
        ["snapshots/epoth_199.pth", "Datos", "Pesos entrenados de LiteIE."],
    ],
)
add_caption(doc, "Tabla 7. Mapa de módulos del repositorio.")

add_heading(doc, "3.3 Módulos clave de la propuesta adaptativa", level=2)

add_para(doc, "Clasificador de iluminación (eval_iluminacion.py):", bold=True)
add_code(doc,
         "def evaluar_iluminacion(frame):\n"
         "    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\n"
         "    media = float(np.mean(gray))\n"
         "    desv  = float(np.std(gray))\n"
         "    pct_oscuro = float(np.mean(gray < 50) * 100.0)\n"
         "    if   media < UMBRAL_BAJO:  clase = 'CRITICA'\n"
         "    elif media < UMBRAL_MEDIO: clase = 'MODERADA'\n"
         "    else:                       clase = 'BIEN'\n"
         "    return {'media': media, 'desv': desv,\n"
         "            'pct_oscuro': pct_oscuro, 'clase': clase}")

add_para(doc, "Gamma adaptativa (mejora_gamma.py):", bold=True)
add_code(doc,
         "def gamma_adaptativo(brillo_medio):\n"
         "    t = np.clip(brillo_medio / 128.0, 0.0, 1.0)\n"
         "    return GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * t\n\n"
         "def aplicar_gamma(frame, gamma):\n"
         "    inv = 1.0 / max(gamma, 1e-6)\n"
         "    tabla = np.array([((i/255.0)**inv)*255 for i in range(256)],\n"
         "                     dtype=np.uint8)\n"
         "    return cv2.LUT(frame, tabla)")

add_para(doc, "Switch principal del sistema adaptativo (sistema_adaptativo.py):", bold=True)
add_code(doc,
         "clase, brillo = clasificar_iluminacion(frame)\n\n"
         "if clase == 'BIEN':\n"
         "    proc = frame\n"
         "elif clase == 'MODERADA':\n"
         "    gamma_usado = gamma_adaptativo(brillo)\n"
         "    proc = aplicar_gamma(frame, gamma_usado)\n"
         "else:  # CRITICA\n"
         "    proc = aplicar_liteie(frame)\n\n"
         "# A partir de aqui: FaceMesh + EAR + somnolencia sobre 'proc'")

add_para(doc, "Inferencia LiteIE adaptada a frames de OpenCV:", bold=True)
add_code(doc,
         "def aplicar_liteie(frame):\n"
         "    h, w = frame.shape[:2]\n"
         "    rw = max(16, (w // 16) * 16)\n"
         "    rh = max(16, (h // 16) * 16)\n"
         "    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)\n"
         "    resized = cv2.resize(rgb, (rw, rh))\n"
         "    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)\n"
         "    tensor = tensor.permute(2,0,1).unsqueeze(0).to(device)\n"
         "    with torch.inference_mode():\n"
         "        enhanced = litie(tensor)\n"
         "    if (rw, rh) != (w, h):\n"
         "        enhanced = F.interpolate(enhanced, size=(h, w),\n"
         "                                 mode='bilinear',\n"
         "                                 align_corners=False)\n"
         "    out = enhanced.squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy()\n"
         "    return cv2.cvtColor((out*255).astype(np.uint8),\n"
         "                        cv2.COLOR_RGB2BGR)")

add_heading(doc, "3.4 Buenas prácticas de implementación adoptadas", level=2)
add_bullets(doc, [
    "Carga única del modelo: LiteIE se instancia y se sube al device una sola "
    "vez al inicio del script, no por frame.",
    "Warmup: el primer frame se procesa sin medir tiempo para absorber la "
    "inicialización de CUDA (o el lazy-load de PyTorch en CPU).",
    "torch.inference_mode(): elimina el bookkeeping de gradientes durante la "
    "inferencia, ahorrando memoria y tiempo.",
    "LUT precalculada para gamma: cv2.LUT en C es órdenes de magnitud más "
    "rápido que pow() en Python por píxel.",
    "Suavizado del EAR: ventana móvil de 5 frames evita falsos positivos por "
    "ruido cuadro a cuadro.",
    "Resolución múltiplo de 16: la red exige H y W divisibles por 16; se "
    "redondea hacia abajo y luego se interpola la salida a la resolución "
    "original.",
])


# =============================================================================
# 4. PRUEBA Y ERROR
# =============================================================================
add_heading(doc, "4. Prueba y error", level=1)

add_heading(doc, "4.1 Lo realizado hasta ahora", level=2)
add_bullets(doc, [
    "Configuración del entorno: Python 3.11.9 + venv con uv, instalación de "
    "todas las dependencias del requirements.txt.",
    "Limpieza del repositorio: separación entre el demo CLAHE/LiteIE (renombrado a "
    "demo_clahe_liteie.py) y el pipeline real con LiteIE entrenado.",
    "Reescritura del demo para usar el LiteIE real (carga de pesos en "
    "snapshots/epoth_199.pth) en lugar de la simulación basada en aumento de "
    "brillo + CLAHE.",
    "Prototipos aislados de cada bloque adaptativo (eval_iluminacion.py, "
    "mejora_gamma.py) para poder ajustar parámetros independientemente.",
    "Integración completa en sistema_adaptativo.py: switch de tres vías + "
    "FaceMesh + EAR + alarma visual.",
    "Verificación de importaciones y carga del modelo en el venv recreado.",
])

add_heading(doc, "4.2 Pruebas pendientes", level=2)
add_todo(doc, "Calibración de umbrales UMBRAL_BAJO y UMBRAL_MEDIO con "
              "grabaciones reales en distintas iluminaciones (día abierto, "
              "interior diurno, atardecer, túnel, noche con farolas, noche "
              "sin farolas).")
add_todo(doc, "Medición de FPS efectivo en cada banda. Esperado: ≈ 30 FPS en "
              "BIEN/MODERADA, descenso en CRITICA según hardware.")
add_todo(doc, "Calibración de UMBRAL_EAR contra el sujeto real (el EAR de "
              "reposo varía según la persona).")
add_todo(doc, "Validación de la mejora de detección de landmarks con LiteIE "
              "vs sin LiteIE en condiciones críticas: comparar tasa de "
              "detección de FaceMesh sobre el mismo vídeo con/sin realce.")
add_todo(doc, "Estabilidad del switch: revisar si el sistema oscila entre "
              "BIEN y MODERADA cerca del umbral; en ese caso introducir "
              "histéresis (umbrales distintos para subir y bajar de banda).")


# =============================================================================
# 5. COMPARACION DE METODOS
# =============================================================================
add_heading(doc, "5. Comparación de métodos probados", level=1)
add_para(
    doc,
    "Se comparará el rendimiento del sistema propuesto contra alternativas. "
    "La tabla a continuación recoge la plantilla de la comparación; los "
    "valores se completarán al término de la fase de pruebas."
)
add_table(
    doc,
    headers=["Método", "PSNR (dB)", "SSIM", "LPIPS", "FPS", "Tasa detección "
             "FaceMesh (%)"],
    rows=[
        ["Sin realce (baseline)", "—", "—", "—", "[PENDIENTE]", "[PENDIENTE]"],
        ["CLAHE (LAB)", "[PENDIENTE]", "[PENDIENTE]", "[PENDIENTE]",
         "[PENDIENTE]", "[PENDIENTE]"],
        ["Gamma adaptativa", "[PENDIENTE]", "[PENDIENTE]", "[PENDIENTE]",
         "[PENDIENTE]", "[PENDIENTE]"],
        ["LiteIE (siempre activo)", "[PENDIENTE]", "[PENDIENTE]",
         "[PENDIENTE]", "[PENDIENTE]", "[PENDIENTE]"],
        ["Sistema adaptativo propuesto", "[PENDIENTE]", "[PENDIENTE]",
         "[PENDIENTE]", "[PENDIENTE]", "[PENDIENTE]"],
    ],
)
add_caption(doc, "Tabla 8. Comparación entre métodos (a completar).")
add_todo(doc, "Ejecutar las cinco configuraciones sobre el mismo conjunto de "
              "secuencias de prueba y completar la tabla.")
add_todo(doc, "Definir cómo medir la \"tasa de detección de FaceMesh\": "
              "fracción de frames donde results.multi_face_landmarks es no "
              "vacío, sobre un vídeo con cara visible en todos los frames.")


# =============================================================================
# 6. ALARMA DE AVISO
# =============================================================================
add_heading(doc, "6. Alarma de aviso", level=1)
add_para(
    doc,
    "Actualmente el sistema dispara una alarma visual (texto en pantalla "
    "\"SOMNOLENCIA DETECTADA!\" en rojo) cuando el contador de frames con EAR "
    "bajo umbral supera FRAMES_CERRADOS. Para uso real en conducción, una "
    "alerta visual no es suficiente: el conductor podría no estar mirando la "
    "pantalla. El plan es complementar con una alarma sonora."
)

add_heading(doc, "6.1 Opciones técnicas para Windows / multiplataforma", level=2)
add_table(
    doc,
    headers=["Librería", "Plataforma", "Pros", "Contras"],
    rows=[
        ["winsound (stdlib)", "Windows", "Incluida en la stdlib, sin "
         "dependencias.", "Solo Windows."],
        ["playsound 1.3", "Multi", "API simple: playsound('alarma.wav').",
         "Bloqueante por defecto; el frame se congelaría."],
        ["simpleaudio", "Multi", "No bloqueante; ideal para alarmas en bucle.",
         "Requiere binarios C; instalación a veces falla."],
        ["pygame.mixer", "Multi", "Robusto y muy probado; control de canales.",
         "Dependencia grande para una sola función."],
        ["sounddevice + numpy", "Multi", "Genera tonos sintéticos sin "
         "archivos .wav.", "Más código para el caso simple."],
    ],
)
add_caption(doc, "Tabla 9. Opciones de librería para alarma sonora.")

add_heading(doc, "6.2 Plan de integración", level=2)
add_numbered(doc, [
    "Elegir winsound (Windows) o pygame.mixer (multiplataforma).",
    "Pre-cargar el sonido al inicio del programa para evitar latencia al "
    "disparar.",
    "Disparar la alarma cuando contador alcanza FRAMES_CERRADOS, en un hilo "
    "aparte para no bloquear el bucle de captura.",
    "Implementar mecanismo anti-repetición: la alarma no debe re-dispararse "
    "cada frame mientras la condición persiste; sólo cuando se reinicia y "
    "vuelve a cruzar el umbral.",
    "Añadir parámetro de duración / volumen.",
])
add_todo(doc, "Implementar el módulo alarma.py y conectarlo al bloque de "
              "detección de somnolencia en sistema_adaptativo.py.")


# =============================================================================
# Anexo: enlace al diagrama mermaid
# =============================================================================
add_heading(doc, "Anexo. Diagramas visuales", level=1)
add_para(
    doc,
    "Los diagramas Mermaid renderizables (arquitectura general, decisión "
    "adaptativa, LiteIE interno, subpipeline EAR y mapa de módulos) están en "
    "el archivo diagrama_sistema.md del repositorio. Cualquier visor que "
    "soporte Mermaid (GitHub, VSCode con extensión Markdown Preview Mermaid, "
    "Obsidian, etc.) los renderiza automáticamente. Si se desea, pueden "
    "convertirse a imágenes PNG con mermaid-cli (npx) para incorporarlos a "
    "este documento en una revisión posterior."
)


# -----------------------------------------------------------------------------
# Guardar
# -----------------------------------------------------------------------------
doc.save(OUT_PATH)
print(f"OK: documento generado en {OUT_PATH}")
