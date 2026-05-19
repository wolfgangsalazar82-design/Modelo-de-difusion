import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def bass_curve(t, p, q):
    """
    Modelo clásico de Bass:
        F(t) = (1 - exp(-(p+q)t)) / (1 + (q/p) exp(-(p+q)t))
    """
    t = np.asarray(t, dtype=float).reshape(-1)

    if p <= 0 or q <= 0:
        return np.full_like(t, np.nan, dtype=float)

    E = np.exp(-(p + q) * t)
    F = (1 - E) / (1 + (q / p) * E)

    # Seguridad numérica
    F = np.clip(F, 0.0, 1.0)
    return F


def bass_sse_log(x, t, Fobs):
    """
    Función objetivo en términos de log(p), log(q).
    """
    p = np.exp(x[0])
    q = np.exp(x[1])

    Fhat = bass_curve(t, p, q)

    if np.any(~np.isfinite(Fhat)):
        return 1e12

    resid = Fhat - Fobs
    return np.sum(resid ** 2)


def _parse_vector(text):
    """
    Convierte un texto con números separados por espacios o comas
    en un arreglo de numpy.
    """
    text = text.strip().replace(",", " ")
    values = np.fromstring(text, sep=" ")
    return values


def bass_clasico_optimizar():
    """
    Calibra el modelo clásico de Bass usando solo F(t) y T.
    No usa red, no usa alpha/beta, no usa weekly_relations.

    Salidas:
        resultado['p'], resultado['q']
        resultado['Fajustada']
        resultado['metricas']
    """
    print("=== Calibración Bass clásico ===")
    T_text = input("Ingrese T (escalar o vector de tiempos): ").strip()
    F_text = input("Ingrese F(t) (vector fila o columna): ").strip()

    T_in = _parse_vector(T_text)
    Fobs = _parse_vector(F_text)

    if T_in.size == 0 or Fobs.size == 0:
        raise ValueError("Debes ingresar valores numéricos válidos para T y F(t).")

    Fobs = Fobs.astype(float).reshape(-1)
    n = Fobs.size

    # Construcción del vector de tiempo
    if T_in.size == 1:
        T = int(np.round(T_in[0]))
        if T != n:
            raise ValueError("Si T es escalar, su valor debe coincidir con la longitud de F(t).")
        t = np.arange(T, dtype=float)  # 0,1,2,...,T-1
    else:
        t = T_in.astype(float).reshape(-1)
        if t.size != n:
            raise ValueError("El vector de T debe tener la misma longitud que F(t).")

    # Validaciones básicas
    if not np.all(np.isfinite(Fobs)) or not np.all(np.isfinite(t)):
        raise ValueError("T y F(t) deben contener solo valores finitos.")

    if np.any(np.diff(t) < 0):
        raise ValueError("El vector de tiempos T debe ser no decreciente.")

    # Reescalamiento si Fobs no está en [0,1]
    escalar = False
    Fobs_original = Fobs.copy()

    if np.max(Fobs) > 1.0 or np.min(Fobs) < 0.0:
        escalar = True
        Fmax = np.max(Fobs)
        if Fmax <= 0:
            raise ValueError("La serie F(t) no puede ser nula o negativa en todos sus valores.")
        Fobs = Fobs / Fmax
        print("Aviso: F(t) fue reescalada dividiendo entre su máximo observado.")

    # Optimización de p y q en log-escala
    x0 = np.log([0.01, 0.50])  # valores iniciales razonables

    opciones = {
        "maxiter": 5000,
        "xatol": 1e-12,
        "fatol": 1e-12,
        "disp": True
    }

    res = minimize(
        bass_sse_log,
        x0,
        args=(t, Fobs),
        method="Nelder-Mead",
        options=opciones
    )

    xopt = res.x
    p = float(np.exp(xopt[0]))
    q = float(np.exp(xopt[1]))

    # Curva ajustada
    Fajustada = bass_curve(t, p, q)

    # Métricas de ajuste
    resid = Fobs - Fajustada
    SSE = np.sum(resid ** 2)
    MSE = np.mean(resid ** 2)
    RMSE = np.sqrt(MSE)
    MAE = np.mean(np.abs(resid))
    L2 = np.linalg.norm(resid)

    SST = np.sum((Fobs - np.mean(Fobs)) ** 2)
    R2 = 1 - SSE / SST if SST > 0 else np.nan

    k = 2  # parámetros: p y q
    if SSE > 0:
        AIC = n * np.log(SSE / n) + 2 * k
        BIC = n * np.log(SSE / n) + k * np.log(n)
    else:
        AIC = -np.inf
        BIC = -np.inf

    # Mostrar resultados
    print("\n================= RESULTADOS =================")
    print(f"p estimado = {p:.12f}")
    print(f"q estimado = {q:.12f}")
    print(f"SSE        = {SSE:.12f}")
    print(f"MSE        = {MSE:.12f}")
    print(f"RMSE       = {RMSE:.12f}")
    print(f"MAE        = {MAE:.12f}")
    print(f"L2         = {L2:.12f}")
    print(f"R2         = {R2:.12f}")
    print(f"AIC        = {AIC:.12f}")
    print(f"BIC        = {BIC:.12f}")
    print(f"Exitflag   = {1 if res.success else 0}")
    print("==============================================\n")

    # Gráfica
    plt.figure(figsize=(8, 5))
    plt.plot(t, Fobs, "o", linewidth=1.5, label="Datos observados")
    plt.plot(t, Fajustada, "-", linewidth=2, label="Modelo Bass ajustado")
    plt.grid(True)
    plt.xlabel("t")
    plt.ylabel("F(t)")
    plt.title(f"Ajuste Bass clásico: p = {p:.4g}, q = {q:.4g}")
    plt.legend(loc="best")
    plt.show()

    if escalar:
        print("Nota: el ajuste se hizo sobre F(t) reescalada a [0,1].")
        print("Si deseas recuperar la escala original, multiplica la curva ajustada por el máximo observado.")

    # Salida estructurada
    resultado = {
        "p": p,
        "q": q,
        "t": t,
        "Fobservada": Fobs,
        "Fajustada": Fajustada,
        "metricas": {
            "SSE": SSE,
            "MSE": MSE,
            "RMSE": RMSE,
            "MAE": MAE,
            "L2": L2,
            "R2": R2,
            "AIC": AIC,
            "BIC": BIC
        },
        "exitflag": 1 if res.success else 0,
        "output": res,
        "reescalada": escalar,
        "Fobservada_original": Fobs_original
    }

    return resultado