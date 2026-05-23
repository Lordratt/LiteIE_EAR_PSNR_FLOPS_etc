# Diagramas del sistema adaptativo de detección de somnolencia

Pipeline en tiempo real que combina evaluación de iluminación, realce adaptativo
(gamma o LiteIE según severidad) y detección de somnolencia por EAR.

---

## 1. Pipeline general

```mermaid
flowchart TD
    A[Camara web] --> B[Evaluar iluminacion<br/>media canal gris]
    B --> C{Clasificacion}
    C -- BIEN >= 130 --> E1[Pass-through]
    C -- MODERADA 80..130 --> E2[Gamma adaptativa LUT]
    C -- CRITICA < 80 --> E3[LiteIE 58 params]
    E1 --> F[FaceMesh + EAR<br/>media movil 5 frames]
    E2 --> F
    E3 --> F
    F --> K{EAR < 0.18 ?}
    K -- si --> L[contador++]
    K -- no --> M[contador = 0]
    L --> N{contador >= 20 ?}
    N -- si --> O[Alerta SOMNOLENCIA]
    N -- no --> P[Sin alerta]
    M --> P
    O --> A
    P --> A
```

| Clase    | Rango media | Realce               | Costo aprox. |
|----------|-------------|----------------------|--------------|
| BIEN     | ≥ 130       | Ninguno              | 0 ms         |
| MODERADA | 80 – 130    | Gamma adaptativa LUT | < 1 ms       |
| CRITICA  | < 80        | LiteIE               | 15 – 40 ms   |

---

## 2. LiteIE — adaptabilidad interna

```mermaid
flowchart TD
    X[Frame 1x3xHxW] --> S[shared_conv x3<br/>+ tanh]
    S --> C[curves -1..1<br/>mapa de correccion]
    X --> M[brillo medio v]
    M --> N{v < 0.1 ?}
    N -- si --> I1[N = 8]
    N -- no --> I2[N = polinomio v<br/>clip 1..15]
    I1 --> L[bucle: x = x + curves * x^2 - x]
    I2 --> L
    L --> Y[Frame mejorado]
```

LiteIE es internamente adaptativo: la propia red decide cuántas iteraciones
del bucle aplicar según el brillo de entrada. Esto se compone con el switch
externo (gamma vs LiteIE) y el gamma_adaptativo dentro de la rama MODERADA,
dando **tres niveles de adaptabilidad** que se acumulan.

---

## 3. Subpipeline EAR / somnolencia

```mermaid
flowchart LR
    F[Frame realzado] --> M[FaceMesh<br/>refine_landmarks]
    M --> P[6 puntos ojo izq<br/>+ 6 puntos ojo der]
    P --> E[EAR = A+B / 2C]
    E --> S[Media movil 5]
    S --> T{EAR < 0.18}
    T -- si --> CTR1[contador++]
    T -- no --> CTR0[contador = 0]
    CTR1 --> AL{contador >= 20}
    AL -- si --> A1[Alerta]
    AL -- no --> A0[Sin alerta]
    CTR0 --> A0
```

Parámetros: `UMBRAL_EAR = 0.18`, `FRAMES_CERRADOS = 20` (~0.7 s a 30 fps).
Landmarks izq `[33, 160, 158, 133, 153, 144]`, der `[362, 385, 387, 263, 373, 380]`.

---

## 4. Mapa de módulos

```mermaid
flowchart LR
    subgraph propuesta
        EI[eval_iluminacion.py]
        MG[mejora_gamma.py]
        SA[sistema_adaptativo.py]
    end
    subgraph pipelines_existentes
        ML[mejora_luz.py]
        MV[mejora_luz_video.py]
        DCL[demo_clahe_liteie.py]
    end
    subgraph evaluacion
        TR[test.py]
        EV[eval_en.py]
        FL[flops.py]
    end
    MOD[model.py<br/>LiteIE]
    SNAP[snapshots/epoth_199.pth]

    SA --> MOD
    ML --> MOD
    MV --> MOD
    DCL --> MOD
    TR --> MOD
    EV --> MOD
    FL --> MOD
    MOD --> SNAP
```
